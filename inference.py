"""Inference script for HW3: Hallucination Type Classification.

Pipeline
--------
1. Parse test PDFs with PyMuPDF (results cached).
2. Retrieve top-K evidence chunks per review sentence (same RAG as training).
3. Load the trained QLoRA adapter.
4. Generate predictions (class name) for each test row.
5. Write hw3_314707048.csv to the project root.

Run:
    conda activate AI
    python inference.py
"""

import os
import re
import json

import fitz  # PyMuPDF
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from unsloth import FastLanguageModel

# ── Inline parse utilities (originally parse.py) ─────────────────────────────

DATA_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "parsed")

_CHUNK_SIZE  = 500   # target characters per chunk
_MIN_PARA_LEN = 30   # ignore very short paragraphs / headers


def _clean_text(text: str) -> str:
    cleaned = []
    for char in text:
        code = ord(char)
        if code == 0 or (1 <= code <= 8) or (11 <= code <= 12) or (14 <= code <= 31) or code == 127:
            continue
        cleaned.append(char)
    result = ''.join(cleaned)
    result = re.sub(r'[ \t]+', ' ', result)
    result = re.sub(r'\n\s*\n\s*\n+', '\n\n', result)
    return result


def _extract_text(pdf_path: str) -> str:
    try:
        doc = fitz.open(pdf_path)
        pages = [page.get_text() for page in doc]
        doc.close()
        return _clean_text("\n".join(pages))
    except Exception as exc:
        print(f"[parse] Warning: could not parse {pdf_path}: {exc}")
        return ""


def _chunk_text(text: str, chunk_size: int = _CHUNK_SIZE, overlap: int = 100) -> list[str]:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text)]
    paragraphs = [p for p in paragraphs if len(p) >= _MIN_PARA_LEN]

    chunks: list[str] = []
    current = ""

    def flush(buf: str) -> None:
        buf = buf.strip()
        if buf:
            chunks.append(buf)

    def split_long_para(para: str) -> list[str]:
        sentences = re.split(r"(?<=[.!?])\s+", para)
        sub_chunks: list[str] = []
        buf = ""
        for sent in sentences:
            if len(buf) + len(sent) + 1 <= chunk_size:
                buf = (buf + " " + sent).strip() if buf else sent
            else:
                flush(buf)
                if sub_chunks or chunks:
                    sub_chunks.append(buf.strip()) if buf.strip() else None
                buf = sent[:chunk_size]
        if buf:
            sub_chunks.append(buf.strip())
        return sub_chunks

    for para in paragraphs:
        if len(current) + len(para) + 2 <= chunk_size:
            current = (current + "\n" + para).strip() if current else para
        else:
            flush(current)
            current = ""
            if len(para) > chunk_size:
                for sc in split_long_para(para):
                    flush(sc)
            else:
                current = para

    flush(current)

    if overlap > 0 and len(chunks) > 1:
        overlapped: list[str] = [chunks[0]]
        for i in range(1, len(chunks)):
            prev = chunks[i - 1]
            overlap_text = prev[-overlap:] if len(prev) >= overlap else prev
            overlapped.append(overlap_text + " " + chunks[i])
        return overlapped

    return chunks


def _cache_path(paper_id: str, split: str) -> str:
    return os.path.join(_CACHE_DIR, split, f"{paper_id}.json")


def _pdf_path(paper_id: str, split: str) -> str:
    return os.path.join(DATA_DIR, "paper_evidence", split, f"{paper_id}.pdf")


def parse_paper(paper_id: str, split: str) -> list[str]:
    cp = _cache_path(paper_id, split)
    if os.path.exists(cp):
        with open(cp, "r", encoding="utf-8") as fh:
            return json.load(fh)
    pdf = _pdf_path(paper_id, split)
    if not os.path.exists(pdf):
        return []
    result = _chunk_text(_extract_text(pdf))
    os.makedirs(os.path.dirname(cp), exist_ok=True)
    with open(cp, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False)
    return result


def find_split(paper_id: str) -> str | None:
    for split in ("test", "train", "dev"):
        if os.path.exists(_pdf_path(paper_id, split)):
            return split
    return None

# ── Config ───────────────────────────────────────────────────────────────────
STUDENT_ID   = "314707048"
ADAPTER_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "adapter_checkpoint")
EMBED_MODEL  = "BAAI/bge-small-en-v1.5"

CACHE_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
MAX_SEQ_LEN  = 2048
MAX_EVIDENCE_LEN = 3000  # Increased from 1500: more context for Number/Temporal detection
MAX_NEW_TOKENS = 16
INFER_BATCH  = 8
TOP_K        = 3

# ── Label mapping ───────────────────────────────────────────────────────────
ID2LABEL = {
    0: "Attribution Failure",
    1: "Entity",
    2: "Number",
    3: "Overgeneralization",
    4: "Temporal",
}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}

SYSTEM_PROMPT = (
    "You are an expert at classifying hallucination types in peer reviews of academic papers. "
    "Given a review sentence and relevant excerpts from the reviewed paper, "
    "analyze the evidence step-by-step, then output exactly one hallucination class name.\n\n"
    "Analysis steps:\n"
    "1. Look for specific numbers/dates in the review sentence\n"
    "2. Check if numbers/dates appear in the paper excerpts\n"
    "3. Identify temporal phrases (e.g., 'recently', 'in 2020')\n"
    "4. Check for overgeneralization or missing citations\n"
    "5. Output the most likely hallucination class"
)


# ── Helpers ──────────────────────────────────────────────────────────────────

def embed_chunks_for_papers(
    paper_ids: list[str],
    paper_chunks: dict[str, list[str]],
    embed_model: SentenceTransformer,
    cache_dir: str,
) -> dict[str, np.ndarray]:
    """Pre-compute and cache normalized chunk embeddings per paper."""
    os.makedirs(cache_dir, exist_ok=True)
    paper_embs: dict[str, np.ndarray] = {}
    for pid in tqdm(paper_ids, desc="embedding chunks"):
        cache_path = os.path.join(cache_dir, f"{pid}.npy")
        chunks = paper_chunks.get(pid, [])
        if not chunks:
            paper_embs[pid] = np.zeros((0, 384), dtype=np.float32)
            continue
        if os.path.exists(cache_path):
            paper_embs[pid] = np.load(cache_path)
            continue
        embs = embed_model.encode(
            chunks, batch_size=256, show_progress_bar=False, normalize_embeddings=True
        ).astype(np.float32)
        np.save(cache_path, embs)
        paper_embs[pid] = embs
    return paper_embs


def retrieve_evidence(
    query: str,
    chunks: list[str],
    chunk_embs: np.ndarray,
    embed_model: SentenceTransformer,
    top_k: int = TOP_K,
    max_len: int = MAX_EVIDENCE_LEN,
) -> str:
    """Retrieve top-k evidence chunks, respecting max_len limit for consistency with training."""
    if chunk_embs.shape[0] == 0:
        return "No paper evidence available."
    q_emb = embed_model.encode(
        [query], batch_size=1, show_progress_bar=False, normalize_embeddings=True
    )
    sims  = (q_emb @ chunk_embs.T)[0]
    indices_sorted = sorted(np.argsort(sims)[::-1][:top_k])
    
    # Build evidence with length limit (MUST match train.py)
    evidence_parts = []
    total_len = 0
    for idx in indices_sorted:
        chunk = chunks[idx]
        if total_len + len(chunk) + 5 > max_len:
            break
        evidence_parts.append(chunk)
        total_len += len(chunk) + 5
    
    if not evidence_parts:
        return chunks[indices_sorted[0]][:max_len]
    
    return "\n---\n".join(evidence_parts)


def build_inference_prompt(text: str, evidence: str) -> str:
    user_msg = (
        f"Review sentence: {text}\n\n"
        f"Relevant paper excerpts:\n{evidence}\n\n"
        "Step 1: Extract key numerical/temporal claims from the review\n"
        "Step 2: Check if these appear in the paper excerpts\n"
        "Step 3: Identify the type of discrepancy\n\n"
        "Classify into one of these hallucination types:\n"
        "- Attribution Failure: missing or wrong citations\n"
        "- Entity: wrong entity name or description\n"
        "- Number: incorrect numerical values\n"
        "- Overgeneralization: claims too broad for evidence\n"
        "- Temporal: wrong time references or sequences\n\n"
        "Final answer: Output ONLY the hallucination type name (no explanation)."
    )
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def parse_label(output: str) -> int:
    """Map free-form model output to a class ID."""
    output = output.strip()

    # Exact match
    if output in LABEL2ID:
        return LABEL2ID[output]

    # Case-insensitive substring search
    lo = output.lower()
    for label, idx in LABEL2ID.items():
        if label.lower() in lo:
            return idx

    # Keyword fallback
    if "attribution" in lo:
        return 0
    if re.search(r"\bentit", lo):
        return 1
    if re.search(r"\bnumber|numeric|statistic", lo):
        return 2
    if "overgenerali" in lo or "general" in lo:
        return 3
    if "temporal" in lo or "tense" in lo or "modali" in lo:
        return 4

    # Default: most common class
    return 0


# ── Main ────────────────────────────────────────────────────────────────────

def main() -> None:
    # 1. Load test CSV
    print("Loading test.csv …")
    test_df = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    print(f"  {len(test_df)} test rows")

    # 2. Embedding model
    print(f"\nLoading embedding model: {EMBED_MODEL}")
    embed_model = SentenceTransformer(EMBED_MODEL)

    # 3. Parse test PDFs (cached)
    print("\nParsing / loading test PDFs …")
    paper_chunks: dict[str, list[str]] = {}
    unique_papers = list(test_df["paper_id"].unique())
    for pid in tqdm(unique_papers, desc="papers"):
        split = find_split(pid)
        paper_chunks[pid] = parse_paper(pid, split) if split else []

    # 3b. Pre-compute / load cached chunk embeddings
    print("\nPre-computing chunk embeddings …")
    emb_cache_dir = os.path.join(CACHE_DIR, "embeddings", "test")
    paper_embs = embed_chunks_for_papers(unique_papers, paper_chunks, embed_model, emb_cache_dir)

    # 4. Build inference prompts with RAG evidence
    print("\nBuilding inference prompts …")
    prompts = []
    for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="prompts"):
        pid      = row["paper_id"]
        chunks   = paper_chunks.get(pid, [])
        c_embs   = paper_embs.get(pid, np.zeros((0, 384), dtype=np.float32))
        evidence = retrieve_evidence(row["text"], chunks, c_embs, embed_model)
        prompts.append(build_inference_prompt(row["text"], evidence))

    # 5. Load trained adapter
    print(f"\nLoading adapter from {ADAPTER_DIR} …")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=ADAPTER_DIR,
        max_seq_length=MAX_SEQ_LEN,
        dtype=None,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)

    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 6. Batch inference
    print("\nGenerating predictions …")
    predictions: list[int] = []

    for start in tqdm(range(0, len(prompts), INFER_BATCH), desc="inference"):
        batch = prompts[start : start + INFER_BATCH]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_SEQ_LEN - MAX_NEW_TOKENS,
        ).to("cuda")

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        prompt_len = inputs["input_ids"].shape[1]
        new_tokens = outputs[:, prompt_len:]
        decoded    = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)

        for out_text in decoded:
            predictions.append(parse_label(out_text))

    # 7. Save submission
    submission = pd.DataFrame({"id": test_df["id"], "label": predictions})
    out_path   = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), f"hw3_{STUDENT_ID}.csv"
    )
    submission.to_csv(out_path, index=False)
    print(f"\nSubmission saved → {out_path}")
    print(f"Label distribution: {submission['label'].value_counts().sort_index().to_dict()}")


if __name__ == "__main__":
    main()
