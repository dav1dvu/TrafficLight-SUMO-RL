"""Modal.com Cloud Training Runner for 3x3 Base & 5x3 Fine-Tuned RL Agents.

Runs CPU-parallel libsumo + PyTorch RL training on 8-16 physical cores and persists
all checkpoints and logs to a Modal Volume (`trafficlight-sumo-rl`).

Usage examples:
  modal run cloud/modal_train.py --task train-3x3 --signal-mode split --agent all --workers 8
  modal run cloud/modal_train.py --task finetune-5x3 --signal-mode split --agent all --workers 8
  modal volume get trafficlight-sumo-rl /models ./models
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import modal

APP_NAME = "trafficlight-sumo-rl"
VOLUME_NAME = "trafficlight-sumo-rl"
REMOTE_APP_DIR = "/app"
REMOTE_VOL_DIR = "/vol"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "eclipse-sumo>=1.21.0",
        "libsumo>=1.21.0",
        "traci>=1.21.0",
        "sumolib>=1.21.0",
        "gymnasium>=0.29.0",
        "numpy>=1.24.0",
        "torch>=2.0.0",
        "pandas>=2.0.0",
        "scipy>=1.10.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.13.0",
    )
    .env({
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHONUNBUFFERED": "1",
    })
    .add_local_dir(
        ".",
        remote_path=REMOTE_APP_DIR,
        ignore=[
            ".git",
            ".pytest_cache",
            ".ruff_cache",
            ".mypy_cache",
            "__pycache__",
            "results",
            "logs",
            "latex",
            "ref",
            "docs",
        ],
    )
)


def _configure_sumo_env() -> None:
    """Export SUMO_HOME and extend PATH from the installed eclipse-sumo wheel."""
    import sumo  # type: ignore[import-not-found]

    sumo_home = sumo.SUMO_HOME
    os.environ["SUMO_HOME"] = sumo_home
    bin_dir = os.path.join(sumo_home, "bin")
    if bin_dir not in os.environ.get("PATH", ""):
        os.environ["PATH"] = f"{bin_dir}:{os.environ.get('PATH', '')}"


def _sync_tree(src: str, dst: str) -> None:
    """Copy directory contents from src to dst without removing unrelated destination files."""
    if not os.path.exists(src):
        return
    os.makedirs(dst, exist_ok=True)
    for root, _dirs, files in os.walk(src):
        rel = os.path.relpath(root, src)
        target_dir = os.path.join(dst, rel) if rel != "." else dst
        os.makedirs(target_dir, exist_ok=True)
        for fname in files:
            shutil.copy2(os.path.join(root, fname), os.path.join(target_dir, fname))


def _execute_training(
    task: str,
    signal_mode: str,
    agent: str,
    workers: int,
    max_episodes: int,
    sim_time: int,
    seed: int,
) -> None:
    """Execute training subprocess inside Modal container and persist artifacts to Volume."""
    _configure_sumo_env()
    os.chdir(REMOTE_APP_DIR)

    # Ensure networks exist (in case local net/3x3 wasn't built before upload)
    if not os.path.exists(os.path.join(REMOTE_APP_DIR, "net", "3x3", "intersection_3x3.net.xml")):
        subprocess.run([sys.executable, "net/build_network.py", "--topology", "all"], check=True)

    # Restore previously persisted models from Volume so finetune-5x3 finds 3x3 checkpoints
    vol_models = os.path.join(REMOTE_VOL_DIR, "models")
    vol_results = os.path.join(REMOTE_VOL_DIR, "results")
    _sync_tree(vol_models, os.path.join(REMOTE_APP_DIR, "models"))

    if task == "train-3x3":
        cmd = [
            sys.executable,
            "experiments/train_agents.py",
            "--topology",
            "3x3",
            "--agent",
            agent,
            "--signal-mode",
            signal_mode,
            "--workers",
            str(workers),
            "--max-episodes",
            str(max_episodes),
            "--sim-time",
            str(sim_time),
            "--seed",
            str(seed),
            "--use-libsumo",
        ]
    elif task == "finetune-5x3":
        init_dir = os.path.join(REMOTE_APP_DIR, "models", "saved_models", "3x3")
        if not os.path.isdir(init_dir):
            raise FileNotFoundError(
                f"3x3 checkpoints directory not found at {init_dir}. Run --task train-3x3 first."
            )
        cmd = [
            sys.executable,
            "experiments/train_agents.py",
            "--topology",
            "5x3",
            "--init-from",
            init_dir,
            "--finetune",
            "--agent",
            agent,
            "--signal-mode",
            signal_mode,
            "--workers",
            str(workers),
            "--max-episodes",
            str(max_episodes),
            "--sim-time",
            str(sim_time),
            "--seed",
            str(seed),
            "--use-libsumo",
        ]
    else:
        raise ValueError(f"Unsupported task {task!r}. Expected 'train-3x3' or 'finetune-5x3'.")

    print(f"[Modal] Running: {' '.join(cmd)}", flush=True)
    try:
        subprocess.run(cmd, check=True)
    finally:
        _sync_tree(os.path.join(REMOTE_APP_DIR, "models"), vol_models)
        _sync_tree(os.path.join(REMOTE_APP_DIR, "results"), vol_results)
        volume.commit()
        print(f"[Modal] Committed models/ and results/ to Volume '{VOLUME_NAME}'.", flush=True)


@app.function(
    image=image,
    cpu=8.0,
    memory=16384,
    timeout=14400,
    volumes={REMOTE_VOL_DIR: volume},
)
def run_training_8c(
    task: str,
    signal_mode: str,
    agent: str,
    workers: int,
    max_episodes: int,
    sim_time: int,
    seed: int,
) -> None:
    _execute_training(task, signal_mode, agent, workers, max_episodes, sim_time, seed)


@app.function(
    image=image,
    cpu=16.0,
    memory=32768,
    timeout=14400,
    volumes={REMOTE_VOL_DIR: volume},
)
def run_training_16c(
    task: str,
    signal_mode: str,
    agent: str,
    workers: int,
    max_episodes: int,
    sim_time: int,
    seed: int,
) -> None:
    _execute_training(task, signal_mode, agent, workers, max_episodes, sim_time, seed)


@app.local_entrypoint()
def main(
    task: str = "train-3x3",
    signal_mode: str = "split",
    agent: str = "all",
    workers: int = 8,
    cpu: int = 8,
    max_episodes: int = 0,
    sim_time: int = 3600,
    seed: int = 10000,
) -> None:
    """Modal CLI entrypoint: dispatch 8-core or 16-core training job."""
    if task not in ("train-3x3", "finetune-5x3"):
        raise ValueError(f"Invalid --task {task!r}. Expected 'train-3x3' or 'finetune-5x3'.")
    if cpu >= 16:
        run_training_16c.remote(task, signal_mode, agent, workers, max_episodes, sim_time, seed)
    else:
        run_training_8c.remote(task, signal_mode, agent, workers, max_episodes, sim_time, seed)
