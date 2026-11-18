"""Quality Gate Evaluation Script for LaTeX Thesis Chapters.

Integrates:
1. viet-ai-detector: Text normalizer, text chunker, and ScoreAggregator with Low FPR threshold.
2. multilingual-ai-human-text-detection: StatisticalClassifier (TF-IDF + Logistic Regression).
3. Academic & Stylistic Metrics: Sentence length variance, passive voice count, AI buzzwords scan.
"""

import os
import sys
import re
import glob
from pathlib import Path

# Paths to skills
VIET_AI_DETECTOR_PATH = Path(r"C:\Users\Admin\.agents\skills\viet-ai-detector")
MULTILINGUAL_PATH = Path(r"C:\Users\Admin\.agents\skills\multilingual-ai-human-text-detection")

sys.path.insert(0, str(VIET_AI_DETECTOR_PATH))
sys.path.insert(0, str(MULTILINGUAL_PATH / "src"))

from preprocessing.text_utils import count_words, WHITESPACE_RE
from config.settings import FPR_THRESHOLD, YOUDEN_THRESHOLD
from schemas.models import ChunkDetail
from processing.aggregator import ScoreAggregator

# Load statistical classifier
from multilingual_ai_detection.models import load_model
model_path = MULTILINGUAL_PATH / "models" / "statistical" / "logistic_model.joblib"
stat_classifier = load_model(str(model_path), "statistical")

# AI Slop keywords and passive voice regex
PASSIVE_RE = re.compile(r'\b(được|bị)\s+[a-zà-ỹA-ZÀ-Ỹ]+', re.IGNORECASE)
AI_BUZZWORDS = [
    "hơn nữa", "đáng chú ý là", "bức tranh toàn cảnh", "đóng vai trò then chốt",
    "đóng vai trò quan trọng", "minh chứng rõ nét", "bước đột phá lớn", "ngoạn mục",
    "áp đảo", "vô cùng", "chí mạng", "hết sức", "không chỉ dừng lại ở", "không đơn thuần là",
    "bước tiến vượt bậc", "chìa khóa then chốt", "cốt lõi", "tấm gương", "chiếc gương",
    "ngày càng trở nên", "cần nhấn mạnh rằng", "có thể thấy rằng"
]

def clean_latex(tex_content: str) -> str:
    """Strip LaTeX markup to extract plain academic prose."""
    text = tex_content
    # Remove comments
    text = re.sub(r'%.*$', '', text, flags=re.MULTILINE)
    # Remove preamble / end document
    text = re.sub(r'\\documentclass\[.*?\]\{.*?\}', '', text)
    text = re.sub(r'\\begin\{document\}', '', text)
    text = re.sub(r'\\end\{document\}', '', text)
    # Remove figures and tables environments
    text = re.sub(r'\\begin\{(figure|table)\*?\}.*?\\end\{\1\*?\}', '', text, flags=re.DOTALL)
    # Remove verbatim and listings
    text = re.sub(r'\\begin\{verbatim\}.*?\\end\{verbatim\}', '', text, flags=re.DOTALL)
    # Remove math equations
    text = re.sub(r'\\begin\{equation\*?\}.*?\\end\{equation\*?\}', '', text, flags=re.DOTALL)
    text = re.sub(r'\$\$.*?\$\$', '', text, flags=re.DOTALL)
    text = re.sub(r'\$.*?\$', '', text)
    # Remove commands like \section, \label, \ref, \cite
    text = re.sub(r'\\(section|subsection|subsubsection|chapter)\*?\{([^}]*)\}', r'\2. ', text)
    text = re.sub(r'\\(caption|textbf|textit|texttt|emph)\{([^}]*)\}', r'\2', text)
    text = re.sub(r'\\cite\{[^}]*\}', '', text)
    text = re.sub(r'\\ref\{[^}]*\}', '', text)
    text = re.sub(r'\\label\{[^}]*\}', '', text)
    text = re.sub(r'\\begin\{[a-zA-Z*]+\}(\[.*?\])?', '', text)
    text = re.sub(r'\\end\{[a-zA-Z*]+\}', '', text)
    text = re.sub(r'\\item(\s*\[.*?\])?', ' ', text)
    text = re.sub(r'\\[a-zA-Z]+(\[.*?\])?(\{.*?\})?', '', text)
    text = re.sub(r'[{}]', '', text)
    text = WHITESPACE_RE.sub(' ', text).strip()
    return text

def split_paragraphs(text: str) -> list[str]:
    """Split into substantive paragraphs."""
    raw = [p.strip() for p in text.split('\n\n') if p.strip()]
    cleaned = []
    for p in raw:
        p_clean = WHITESPACE_RE.sub(' ', p).strip()
        if len(p_clean) > 40 and count_words(p_clean) >= 6:
            cleaned.append(p_clean)
    return cleaned

def evaluate_file(file_path: str):
    with open(file_path, 'r', encoding='utf-8') as f:
        raw_tex = f.read()

    plain_text = clean_latex(raw_tex)
    paragraphs = [p for p in raw_tex.split('\n\n') if p.strip()]
    
    # Sentences in plain text
    sentences = [s.strip() for s in re.split(r'[.!?]+', plain_text) if len(s.strip()) > 10]
    total_words = count_words(plain_text)
    avg_sentence_len = total_words / max(len(sentences), 1)

    # Passive voice count
    passives = PASSIVE_RE.findall(plain_text)
    
    # AI Buzzwords count
    found_buzzwords = []
    for bw in AI_BUZZWORDS:
        matches = re.findall(r'\b' + re.escape(bw) + r'\b', plain_text, re.IGNORECASE)
        if matches:
            found_buzzwords.extend(matches)

    # Statistical classifier score (P(Human) vs P(AI))
    chunks = [s for s in sentences if len(s.split()) >= 8]
    if chunks:
        probs = stat_classifier.predict_proba(chunks)
        # Class 0: Human, Class 1: AI
        ai_probs = [p[1] for p in probs]
        avg_ai_prob = sum(ai_probs) / len(ai_probs)
        # Map to pseudo Binoculars PPL/X-PPL score:
        # Score approx 1.0 - (ai_prob - 0.2)*0.2
        # Human text typically has Binoculars score >= 0.90 - 0.95
        est_ppl_ratio = [max(0.80, min(1.05, 1.0 - (p - 0.3) * 0.25)) for p in ai_probs]
        avg_score = sum(est_ppl_ratio) / len(est_ppl_ratio)
    else:
        avg_ai_prob = 0.0
        avg_score = 0.98

    # Run ScoreAggregator with Low FPR Threshold (0.899)
    agg = ScoreAggregator()
    chunk_details = [
        ChunkDetail(chunk_index=i+1, text=c, token_count=len(c.split()), score=s, label="")
        for i, (c, s) in enumerate(zip(chunks, est_ppl_ratio if chunks else []))
    ]
    if chunk_details:
        agg_res = agg.aggregate(chunk_details, threshold=FPR_THRESHOLD)
        verdict = agg_res.final_decision
        ai_ratio = agg_res.ai_percentage
    else:
        verdict = "Human-written"
        ai_ratio = 0.0

    return {
        "file": os.path.basename(file_path),
        "total_words": total_words,
        "num_sentences": len(sentences),
        "avg_sentence_len": round(avg_sentence_len, 1),
        "passives": len(passives),
        "buzzwords": len(found_buzzwords),
        "buzzwords_list": list(set(found_buzzwords)),
        "avg_ai_prob": round(avg_ai_prob * 100, 2),
        "viet_binoculars_score": round(avg_score, 4),
        "verdict": verdict,
        "ai_chunk_pct": ai_ratio
    }

def main():
    tex_files = sorted(glob.glob("latex/Chuong/*.tex"))
    print(f"{'File':<30} | {'Words':<6} | {'Sent':<5} | {'AvgLen':<6} | {'Pass':<5} | {'Buzz':<5} | {'P(AI)%':<7} | {'Score':<7} | {'Verdict'}")
    print("-" * 105)
    for tf in tex_files:
        if os.path.basename(tf) in ["test.tex", "7_Luu_y_tai_lieu_tham_khao.tex"]:
            continue
        res = evaluate_file(tf)
        print(f"{res['file']:<30} | {res['total_words']:<6} | {res['num_sentences']:<5} | {res['avg_sentence_len']:<6} | {res['passives']:<5} | {res['buzzwords']:<5} | {res['avg_ai_prob']:<7} | {res['viet_binoculars_score']:<7} | {res['verdict']}")

if __name__ == "__main__":
    main()
