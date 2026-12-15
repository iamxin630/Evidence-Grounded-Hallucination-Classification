# Evidence-Grounded Hallucination Classification｜以論文證據為依據的幻覺類型分類

結合 RAG 證據檢索與 QLoRA 微調的五分類系統：給定學術論文審查意見（peer review）中的一句話，先從被審查論文 PDF 中檢索最相關的證據段落，再由微調後的 Qwen2.5-3B-Instruct 判斷該句屬於哪一種幻覺類型。

## 亮點與成果

- **Evidence-grounded 分類**：不只看審查句本身，而是先以 dense retrieval 從原論文中找出 top-3 證據段落（合計上限 3,000 字元），讓模型對照證據判斷幻覺類型。
- **五類幻覺分類**：Attribution Failure、Entity、Number、Overgeneralization、Temporal，涵蓋引用缺失、實體錯誤、數字錯誤、過度推論與時間錯誤。
- **類別不平衡處理**：訓練資料存在約 **15:1** 的嚴重類別不平衡，以分層 oversampling 將少數類（Number、Temporal）提升至每類 800 筆、其餘類別 500 筆。
- **參數高效微調**：以 Unsloth 對 4-bit 量化的 Qwen2.5-3B-Instruct 做 QLoRA（r=16、alpha=32、rsLoRA），並以 `train_on_responses_only` 只對答案（類別名稱）計算損失。
- **完整推論產出**：repo 內附 test set 的實際預測結果，共 **1,778 筆**（`id`、`label` 兩欄）。
- **快取設計**：PDF 解析分塊與 chunk embeddings 皆快取於 `cache/`，重複執行不需重新解析與編碼。

## 技術棧

Python 3.10+ · PyTorch · Transformers · Unsloth · PEFT／TRL（QLoRA、SFT）· Sentence Transformers（BAAI/bge-small-en-v1.5）· PyMuPDF · scikit-learn · pandas · NumPy

需要支援 CUDA 的 GPU（以 CUDA 12.x 測試）。

## 系統架構與方法

```text
論文 PDF（paper_evidence/）
        │  PyMuPDF 抽取文字
        ▼
段落分塊（目標 500 字元／塊、100 字元 overlap、忽略 < 30 字元短段落）
        │  BAAI/bge-small-en-v1.5 編碼（normalized embeddings，快取）
        ▼
審查句 ──► Dense Retrieval（cosine similarity）──► Top-3 證據段落（≤ 3,000 字元）
                                                        │
                                                        ▼
                              Prompt（system 指令 + 證據 + 審查句）
                                                        │
                                                        ▼
                     Qwen2.5-3B-Instruct（4-bit）+ QLoRA adapter
                                                        │
                                                        ▼
                                          幻覺類別（五分類）
```

### 1. PDF 解析與分塊（`parse.py`）

- 以 PyMuPDF 抽取論文全文，清理空白與雜訊後依段落累積分塊：每塊目標 500 字元、塊間 100 字元 overlap；過長段落再依句子邊界切分，忽略短於 30 字元的段落（如標題、頁首）。
- 解析結果快取於 `cache/parsed/{split}/`。

### 2. 證據檢索（RAG）

- 每篇論文的 chunks 以 `BAAI/bge-small-en-v1.5` 編碼為 normalized embeddings 並快取於 `cache/embeddings/`。
- 以審查句為 query 做 cosine similarity 檢索，取 top-3 chunks 依原文順序拼接為證據，總長上限 3,000 字元（至少保留第一塊）。
- 訓練與推論使用完全相同的檢索流程，確保 evidence 分布一致。

### 3. QLoRA 微調（`train.py`）

- 基底模型：`unsloth/Qwen2.5-3B-Instruct-bnb-4bit`（4-bit 載入），最大序列長度 2,048。
- LoRA 設定：r=16、alpha=32、dropout=0.05、rsLoRA，target modules 為 `q/k/v/o/gate/up/down_proj`。
- 訓練設定：3 epochs、per-device batch size 2、gradient accumulation 16（有效 batch size 32）、learning rate 1e-4（linear schedule、warmup ratio 0.1）、`adamw_8bit` optimizer、weight decay 0.01、`max_grad_norm=0.3`（嚴格梯度裁剪以避免梯度爆炸）、seed 42。
- System prompt 引導模型逐步檢查：句中數字／日期是否出現在論文證據中、是否有時間性措辭、是否有過度推論或缺失引用，最後輸出單一類別名稱；訓練時只對 assistant 回覆（類別名稱）計算損失。
- 訓練後在 dev set 以 greedy decoding（`max_new_tokens=16`）逐筆推論並計算 macro F1，再將 LoRA adapter 儲存至 `adapter_checkpoint/`。

### 4. 推論（`inference.py`）

- 完全自包含的腳本：PDF 解析邏輯直接內嵌，無需依賴 `parse.py`。
- 對 test set 逐筆檢索證據、組 prompt，以 batch size 8 推論（greedy decoding），再以關鍵字比對將模型輸出解析為類別 id，輸出預測 CSV（`id`、`label`）。

### 類別定義

| Label | 類別 | 說明 |
| --- | --- | --- |
| 0 | Attribution Failure | 主張缺乏引用或歸因錯誤 |
| 1 | Entity | 實體（名稱、方法、資料集等）錯誤 |
| 2 | Number | 數字與論文內容不符 |
| 3 | Overgeneralization | 過度推論、超出證據範圍 |
| 4 | Temporal | 時間相關敘述錯誤 |

## 專案結構

```text
.
├── train.py            # 訓練：PDF 解析 → 證據檢索 → oversampling → QLoRA 微調 → dev macro F1
├── inference.py        # 推論：自包含完整流程，輸出預測 CSV
├── parse.py            # PDF 文字抽取與分塊（train.py 使用；inference.py 內嵌相同邏輯）
├── predictions.csv       # test set 預測結果（1,778 筆，id + label）
├── requirements.txt    # Python 依賴
└── README.md
```

執行時另需自行準備 `data/` 目錄（資料集未包含於 repo）：

```text
data/
├── train.csv                  # 訓練集標籤（id、paper_id、text、label）
├── dev.csv                    # 驗證集標籤
├── test.csv                   # 測試集（無 label 欄位）
├── classes.json               # 類別 id ↔ 名稱對應
├── sample_submission.csv      # 提交格式範例
└── paper_evidence/
    ├── train/paper_<id>.pdf   # 訓練集論文 PDF
    ├── dev/paper_<id>.pdf     # 驗證集論文 PDF
    └── test/paper_<id>.pdf    # 測試集論文 PDF
```

## 如何執行

### 1. 建立環境

```bash
conda create -n AI python=3.10 -y
conda activate AI
```

Unsloth 需依照特定順序安裝：

```bash
# 1. 先安裝對應 CUDA 版本的 PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 2. 安裝 Unsloth
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"

# 3. 安裝其餘相依套件
pip install -r requirements.txt
```

### 2. 準備資料

將資料集依上方結構放置於 `data/` 目錄。`train.csv`、`dev.csv`、`test.csv` 至少須包含 `id`、`paper_id`、`text` 三欄；`test.csv` 不需要 `label` 欄位。

### 3. 訓練與推論

```bash
# QLoRA 微調，adapter 儲存至 adapter_checkpoint/，並輸出 dev macro F1
python train.py

# 完整推論流程（PDF 解析 → 證據檢索 → 模型推測），輸出預測 CSV 至專案根目錄
python inference.py
```

> 備註：解析分塊快取於 `cache/parsed/{split}/`、embeddings 快取於 `cache/embeddings/`；如需強制重新解析與重新計算嵌入，刪除 `cache/` 目錄即可。

## 實驗結果

- **Dev 評估**：`train.py` 訓練完成後會在 dev set 上計算並印出 macro F1；repo 未保存該次執行的數值紀錄，故不在此回報未驗證的分數。
- **Test 預測產出**：共 **1,778 筆**，預測類別分布如下（test set 無公開標籤，無法計算準確率）：

| Label | 類別 | 預測筆數 |
| --- | --- | --- |
| 0 | Attribution Failure | 565 |
| 1 | Entity | 620 |
| 2 | Number | 56 |
| 3 | Overgeneralization | 515 |
| 4 | Temporal | 22 |

預測分布呈現與訓練資料相同的長尾特性：Number 與 Temporal 為少數類，這也是訓練時對此兩類加強 oversampling（每類 800 筆）的原因。
