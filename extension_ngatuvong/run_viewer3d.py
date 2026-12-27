"""Serve and open the standalone 3D WebGL (Three.js) Ngã tư Vọng SUMO Viewer in the default browser.

Serves `extension_ngatuvong/` on localhost (so `viewer3d/` can read `bg/ngatuvong_sat_merged.jpg`
and `viewer3d/data/*.json` cleanly with zero CORS issues, 100% offline).

Usage:
  python extension_ngatuvong/run_viewer3d.py
  python extension_ngatuvong/run_viewer3d.py --port 8765 --no-open
"""

from __future__ import annotations

import argparse
import functools
import http.server
import socketserver
import threading
import webbrowser
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Ngã tư Vọng 3D WebGL Viewer (Three.js + SUMO real data).")
    parser.add_argument("--port", type=int, default=8765, help="Local HTTP port (default: 8765).")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open browser window.")
    args = parser.parse_args()

    handler = functools.partial(QuietHandler, directory=str(BASE_DIR))
    socketserver.TCPServer.allow_reuse_address = True

    with socketserver.TCPServer(("127.0.0.1", args.port), handler) as httpd:
        url = f"http://127.0.0.1:{args.port}/viewer3d/"
        print(f"Ngã tư Vọng 3D Viewer đang chạy tại: {url}")
        print("Điều khiển: Lăn chuột = Zoom In/Out | Chuột trái + kéo = Xoay 360° | Chuột phải + kéo = Di chuyển (Pan)")
        print("Nhấn Ctrl+C để dừng máy chủ.")
        if not args.no_open:
            threading.Timer(0.6, lambda: webbrowser.open(url)).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nĐã dừng máy chủ 3D Viewer.")


if __name__ == "__main__":
    main()
