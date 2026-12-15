# HW3 — 幻覺類型分類

學號：**314707048**

---

## 環境設置

需要 Python 3.10+，以及支援 CUDA 的 GPU（以 CUDA 12.x 測試）。

### 建立並啟動 conda 環境

```bash
conda create -n AI python=3.10 -y
conda activate AI
```

### 安裝套件

Unsloth 需依照特定順序安裝，請依序執行：

```bash
# 1. 先安裝對應 CUDA 版本的 PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 2. 安裝 Unsloth
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"

# 3. 安裝其餘相依套件
pip install -r requirements.txt
```

---

## 資料擺放位置

請將所有資料集檔案放置於 `data/` 目錄下，結構如下：

```
HW3/
├── data/
│   ├── train.csv                  # 訓練集標籤
│   ├── dev.csv                    # 驗證集標籤
│   ├── test.csv                   # 測試集（無標籤）
│   ├── classes.json               # 類別 id ↔ 名稱對應
│   ├── sample_submission.csv      # 提交格式範例
│   └── paper_evidence/
│       ├── train/
│       │   └── paper_<id>.pdf     # 訓練集論文 PDF
│       ├── dev/
│       │   └── paper_<id>.pdf     # 驗證集論文 PDF
│       └── test/
│           └── paper_<id>.pdf     # 測試集論文 PDF
```

`train.csv`、`dev.csv`、`test.csv` 至少須包含 `id`、`paper_id`、`text` 三欄。  
`test.csv` 不需要 `label` 欄位。

---

## 執行指令

### 訓練

使用 QLoRA 對 `Qwen2.5-3B-Instruct` 進行微調，並將 LoRA adapter 儲存至 `adapter_checkpoint/`。

```bash
conda activate AI
python train.py
```

訓練完成後，adapter 會儲存於：

```
HW3/adapter_checkpoint/
```

### 推測（產生提交結果）

執行完整推測流程（PDF 解析 → RAG 證據檢索 → 模型推測），並輸出提交檔案。

```bash
conda activate AI
python inference.py
```

輸出檔案：

```
HW3/hw3_314707048.csv
```

`inference.py` 為完全自包含的腳本，PDF 解析邏輯已直接內嵌於其中，無需依賴外部的 `parse.py`。

---

## 備注

- 解析後的 PDF 分塊結果會快取於 `cache/parsed/{split}/`，避免重複執行時重新解析。
- 分塊的向量嵌入同樣快取於 `cache/embeddings/`。
- 如需強制重新解析與重新計算嵌入，刪除 `cache/` 目錄即可。
