""" 
HW3: Hallucination Type Classification.

Pipeline
--------
1. Parse all training PDFs with PyMuPDF (results cached).
2. Retrieve top-K evidence chunks per review sentence via dense retrieval
   (sentence-transformers BAAI/bge-small-en-v1.5, open-source).
3. Oversample minority classes to reduce the severe 15:1 imbalance.
4. Instruction fine-tune unsloth/Qwen2.5-3B-Instruct-bnb-4bit with QLoRA.
5. Save LoRA adapter to adapter_checkpoint/.

Run:
    python train.py
"""

import os
import random

# unsloth must be imported first for optimizations
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from trl import SFTConfig, SFTTrainer

from parse import DATA_DIR, find_split, parse_paper

# ── Hyper-parameters ────────────────────────────────────────────────────────
BASE_MODEL   = "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"
ADAPTER_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "adapter_checkpoint")
CACHE_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
EMBED_MODEL  = "BAAI/bge-small-en-v1.5"       # open-source embedding model

MAX_SEQ_LEN  = 2048
LORA_R       = 16
LORA_ALPHA   = 32
LORA_DROPOUT = 0.05
TOP_K        = 3      # evidence chunks per query
TARGET_PER_CLASS = 500  # Moderate oversampling: avoids 236K+ grad explosions (too much repetition) but ensures minority class learning
EPOCHS       = 3
BATCH_SIZE   = 2
GRAD_ACCUM   = 16  # Doubled from 8 to smooth gradients with larger effective batch
LR           = 1e-4  # Reduced from 2e-4: at 2e-4 + oversampling, gradients exploded
MAX_EVIDENCE_LEN = 3000  # Increase from 1500: includes more context for Number/Temporal detection
SEED         = 42

# ── Label mapping ───────────────────────────────────────────────────────────
ID2LABEL = {
    0: "Attribution Failure",
    1: "Entity",
    2: "Number",
    3: "Overgeneralization",
    4: "Temporal",
}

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


# ── Helpers ─────────────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def embed_chunks_for_papers(
    paper_ids: list[str],
    paper_chunks: dict[str, list[str]],
    embed_model: SentenceTransformer,
    cache_dir: str,
) -> dict[str, np.ndarray]:
    """Pre-compute and cache chunk embeddings per paper (normalized).

    Returns dict: paper_id → ndarray of shape (n_chunks, dim)
    """
    os.makedirs(cache_dir, exist_ok=True) # 確保快取目錄存在
    paper_embs: dict[str, np.ndarray] = {} # 用來放論文 ID 及其對應矩陣

    for pid in tqdm(paper_ids, desc="embedding chunks"):
        cache_path = os.path.join(cache_dir, f"{pid}.npy")
        chunks = paper_chunks.get(pid, []) # 從字典中提取該論文的所有文字片段
        if not chunks: # 如果論文沒有內容，直接存一個空的 (0, dim) 矩陣
            paper_embs[pid] = np.zeros((0, 384), dtype=np.float32)
            continue
        if os.path.exists(cache_path): # 如果快取檔案存在，直接載入
            paper_embs[pid] = np.load(cache_path)
            continue
        # 計算嵌入向量，使用 sentence-transformers 模型，並且進行正規化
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
    """Return top-k chunks joined by separator, limited to max_len characters.
    
    This prevents pathologically long sequences that cause gradient explosions.
    """
    if len(chunks) == 0 or chunk_embs.shape[0] == 0:
        return "No paper evidence available."
    
    # 將評論文字轉換為數值向量
    q_emb = embed_model.encode(
        [query], batch_size=1, show_progress_bar=False, normalize_embeddings=True
    )
    sims    = (q_emb @ chunk_embs.T)[0]
    indices = np.argsort(sims)[::-1][:top_k]
    indices_sorted = sorted(indices)
    
    # Build evidence string with length limit
    evidence_parts = []
    total_len = 0
    for idx in indices_sorted:
        chunk = chunks[idx]
        if total_len + len(chunk) + 5 > max_len:  # +5 for separator
            break
        evidence_parts.append(chunk)
        total_len += len(chunk) + 5
    
    if not evidence_parts:
        return chunks[indices_sorted[0]][:max_len]  # At least return first chunk
    
    return "\n---\n".join(evidence_parts)


def build_training_prompt(text: str, evidence: str, label_name: str) -> str:
    """Return a fully-formatted Qwen2.5 chat prompt for SFT with CoT guidance."""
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
        f"<|im_start|>assistant\n{label_name}<|im_end|>"
    )


def oversample(df: pd.DataFrame, target_dict: dict, seed: int) -> pd.DataFrame:
    """Upsample each class to target samples (per-class flexibility).
    Args:
        target_dict: dict mapping label -> target count. If label not in dict, skip oversampling.
    """
    parts = []
    for label in sorted(df["label"].unique()):
        sub = df[df["label"] == label] # 抽出目前這個類別的所有資料
        target = target_dict.get(label, len(sub))  # Use provided target, or keep original count
        if len(sub) < target:
            n_rep = (target // len(sub)) + 1 # 計算需要複製幾倍
            sub = pd.concat([sub] * n_rep, ignore_index=True).iloc[:target] # 複製並截斷到目標數量
        parts.append(sub)
    return (
        pd.concat(parts, ignore_index=True)
        .sample(frac=1, random_state=seed) # 將所有資料隨機打亂
        .reset_index(drop=True) # 重置索引
    )


# ── Main ────────────────────────────────────────────────────────────────────

def main() -> None:
    set_seed(SEED)

    # 1. Load training CSV
    print("Loading train.csv …")
    train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    print(f"  {len(train_df)} rows, label distribution: {train_df['label'].value_counts().to_dict()}")

    # 2. Load sentence-transformer embedding model
    print(f"\nLoading embedding model: {EMBED_MODEL}")
    embed_model = SentenceTransformer(EMBED_MODEL)

    # 3. Parse all training PDFs (cached)
    print("\nParsing / loading paper PDFs …")
    paper_chunks: dict[str, list[str]] = {}
    unique_papers = list(train_df["paper_id"].unique())
    for pid in tqdm(unique_papers, desc="papers"):
        split = find_split(pid)
        paper_chunks[pid] = parse_paper(pid, split) if split else []

    # 3b. Pre-compute + cache chunk embeddings per paper
    print("\nPre-computing chunk embeddings (cached per paper) …")
    emb_cache_dir = os.path.join(CACHE_DIR, "embeddings", "train")
    paper_embs = embed_chunks_for_papers(unique_papers, paper_chunks, embed_model, emb_cache_dir)

    # 4. Oversample minority classes (optional, disabled for stability test)
    if TARGET_PER_CLASS is not None:
        print("\nOversampling minority classes …")
        # Per-class targets: boost Temporal (4) & Number (2) to 800, others to 500
        target_dict = {
            0: TARGET_PER_CLASS,      # Attribution Failure: 500
            1: TARGET_PER_CLASS,      # Entity: 500
            2: 800,                    # Number (minority): 800
            3: TARGET_PER_CLASS,      # Overgeneralization: 500
            4: 800,                    # Temporal (minority): 800
        }
        train_df = oversample(train_df, target_dict, SEED)
        print(f"  After oversampling: {train_df['label'].value_counts().to_dict()}")
    else:
        print("\nSkipping oversampling (stability test mode)")
        print(f"  Original distribution: {train_df['label'].value_counts().to_dict()}")

    # 5. Build SFT prompts with RAG evidence
    print("\nBuilding training prompts with RAG evidence …")
    records = []
    for _, row in tqdm(train_df.iterrows(), total=len(train_df), desc="prompts"):
        pid        = row["paper_id"]
        text       = row["text"]
        label_name = ID2LABEL[int(row["label"])]
        chunks     = paper_chunks.get(pid, [])
        c_embs     = paper_embs.get(pid, np.zeros((0, 384), dtype=np.float32))
        evidence   = retrieve_evidence(text, chunks, c_embs, embed_model) # 拿評論去跟該論文的所有片段向量做比對
        prompt     = build_training_prompt(text, evidence, label_name)
        records.append({"text": prompt})

    dataset = Dataset.from_list(records)
    print(f"  Dataset size: {len(dataset)}")

    # 6. Load base model with QLoRA
    print(f"\nLoading base model: {BASE_MODEL}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        max_seq_length=MAX_SEQ_LEN,
        dtype=None,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_R,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
        use_rslora=True,
    )

    # 7. Train
    sft_args = SFTConfig(
        output_dir="./training_output",
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        num_train_epochs=EPOCHS,
        learning_rate=LR,
        warmup_ratio=0.1,
        lr_scheduler_type="linear",
        fp16=False,  # Force FP32 for numerical stability (critical after gradient explosions)
        bf16=False,
        optim="adamw_8bit",
        weight_decay=0.01,
        max_grad_norm=0.3,  # Tightened from 0.5: ultra-strict clipping
        logging_steps=10,
        save_strategy="no",
        report_to="none",
        seed=SEED,
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=sft_args,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LEN,
        packing=False,
    )

    # Train only on the assistant response (class name), not on system/user parts
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )

    print("\nStarting QLoRA fine-tuning …")
    trainer.train()

    # 8. Evaluate on dev set
    print("\nEvaluating on dev set …")
    dev_df = pd.read_csv(os.path.join(DATA_DIR, "dev.csv"))
    dev_records = []
    dev_paper_chunks = {}
    dev_paper_embs = {}
    
    unique_dev_papers = list(dev_df["paper_id"].unique())
    for pid in tqdm(unique_dev_papers, desc="dev papers"):
        split = find_split(pid)
        dev_paper_chunks[pid] = parse_paper(pid, split) if split else []
    
    emb_cache_dir_dev = os.path.join(CACHE_DIR, "embeddings", "dev")
    dev_paper_embs = embed_chunks_for_papers(unique_dev_papers, dev_paper_chunks, embed_model, emb_cache_dir_dev)
    
    for _, row in tqdm(dev_df.iterrows(), total=len(dev_df), desc="dev inference"):
        pid = row["paper_id"]
        text = row["text"]
        chunks = dev_paper_chunks.get(pid, [])
        c_embs = dev_paper_embs.get(pid, np.zeros((0, 384), dtype=np.float32))
        evidence = retrieve_evidence(text, chunks, c_embs, embed_model)
        user_msg = (
            f"Review sentence: {text}\n\n"
            f"Relevant paper excerpts:\n{evidence}\n\n"
            "Classify the review sentence into exactly one hallucination type:\n"
            "- Attribution Failure\n"
            "- Entity\n"
            "- Number\n"
            "- Overgeneralization\n"
            "- Temporal\n\n"
            "Answer with only the class name."
        )
        prompt = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n"
        dev_records.append({"text": prompt, "label": int(row["label"])})
    
    # Simple batch inference on dev set
    from sklearn.metrics import f1_score
    model.eval()
    predictions = []
    label2id = {v: k for k, v in ID2LABEL.items()}
    
    with torch.no_grad():
        for record in tqdm(dev_records, desc="dev batch eval"):
            inputs = tokenizer(record["text"], return_tensors="pt").to("cuda")
            prompt_len = inputs["input_ids"].shape[1]  # Length of prompt tokens
            outputs = model.generate(**inputs, max_new_tokens=16, do_sample=False)
            # CRITICAL FIX: Only decode the NEW tokens (not the prompt)
            # This matches inference.py logic: outputs[:, prompt_len:]
            generated_text = tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True)
            # Extract class name from generated output
            pred_label = 0
            for class_name, class_id in label2id.items():
                if class_name.lower() in generated_text.lower():
                    pred_label = class_id
                    break
            predictions.append(pred_label)
    
    dev_labels = [r["label"] for r in dev_records]
    macro_f1 = f1_score(dev_labels, predictions, average="macro", zero_division=0)
    print(f"\n📊 Dev Macro F1: {macro_f1:.4f}")
    print(f"   Predictions distribution: {pd.Series(predictions).value_counts().to_dict()}")

    # 9. Save LoRA adapter
    print(f"\nSaving adapter to {ADAPTER_DIR} …")
    os.makedirs(ADAPTER_DIR, exist_ok=True)
    model.save_pretrained(ADAPTER_DIR)
    tokenizer.save_pretrained(ADAPTER_DIR)
    print("Training complete!")


if __name__ == "__main__":
    main()
