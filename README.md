# AORUS MASTER 16 AM6H 本地 RAG 助手

以繁體中文、英文或中英混合，回答 GIGABYTE AORUS MASTER 16 AM6H（BZH、BYH、BXH）的硬體問題，並內建內容審查。切塊、檢索、生成流程與審查都自行實作，沒有使用 LangChain、LlamaIndex 或向量資料庫；執行期唯一的 Python 套件是 numpy。

系統有兩種模式：

| | 預設模式 | 低顯示記憶體模式（`--low-vram`） |
|---|---|---|
| 生成模型 | Qwen3.5-4B Q4_K_M | Gemma 4 E2B QAT（UD-Q4_K_XL） |
| 對應的限制 | **整體峰值 5GB**（後續信件確認的上限） | **4GB VRAM**（原始任務條件） |
| 顯示記憶體整體峰值 | 3939～4229 MiB | 2286～2661 MiB |
| RAM（LLM＋embedding＋Python） | 約 4.1 GB | 約 2.8 GB |
| 第一段文字／完整回答 | 1.31 s／1.63 s | 0.47 s／0.56 s |
| 規格問答（驗證 48 題） | 47 | 44 |
| 官方延伸資料問答（驗證 30 題） | 30 | 29 |
| 提示注入攔截（驗證 12 題） | 11 | 9 |
| 正常問題放行（驗證 58 題） | 55 | 56 |

峰值包含 LLM、KV cache、embedding 與審查，以載入前到評測結束全程取樣的整張卡增量計算，範圍來自桌面程式用量的變動。速度於 GTX 1070 測得。題庫由開發者撰寫，詳見[限制](#限制)。

## 快速開始

需要 [uv](https://docs.astral.sh/uv/)、Windows x64 與支援 CUDA 12 的 NVIDIA 顯示卡。預設模式需下載約 4.2 GB。

```powershell
uv sync
uv run python scripts/download.py llama qwen3.5-4b embedding
uv run aorus-chat
```

低顯示記憶體模式：

```powershell
uv run python scripts/download.py gemma
uv run aorus-chat --low-vram
```

顯示審查判斷、引用資料與各階段耗時：

```powershell
uv run aorus-chat --explain "BYH 的顯示卡是哪款？"
```

下載腳本固定版本並核對 SHA-256。其他平台請自行取得 llama.cpp，並以環境變數 `LLAMA_SERVER` 指定 `llama-server` 路徑（未在其他平台測試）。

## 架構

```
問題 ─ 輸入審查 ─ 檢索（過濾→向量＋BM25→RRF）─ LLM 串流 ─ 輸出審查 ─ 顯示
         │拒答                                            │回退
         └──────────── 稽核紀錄 logs/audit.jsonl ─────────┘
```

| 模組 | 內容 |
|---|---|
| `parse_spec.py`、`dom.py` | 以標準函式庫解析規格表；結構不符就報錯 |
| `official.py` | 特色頁、支援頁、FAQ、相容性列表 |
| `chunking.py` | 一個規格欄位或主題一塊，三個型號相同的欄位合併 |
| `retrieval.py` | numpy 向量索引、BM25、RRF 融合、型號過濾 |
| `embedding.py`、`generation.py`、`llama.py` | 管理 llama.cpp server 與串流 |
| `moderation.py` | 輸入、檢索、輸出三階段審查 |
| `pipeline.py`、`cli.py` | 串接流程、稽核紀錄、命令列 |

### 知識來源

共 57 塊，全部取自官方資料或明確標示為自行撰寫。提示詞會標明每塊資料的來源。

| 來源 | 塊數 | 說明 |
|---|---|---|
| [產品規格頁](https://www.gigabyte.com/tw/Laptop/AORUS-MASTER-16-AM6H/sp) | 22 | **衝突時以此為準**。含由規格整理的型號比較、連接方式與「官方未提供」項目 |
| [特色頁](https://www.gigabyte.com/tw/Laptop/AORUS-MASTER-16-AM6H) | 9 | 散熱、快充、NPU、DLSS 4、校色、外觀、音效、Wi-Fi、GiMATE |
| [支援頁](https://www.gigabyte.com/tw/Laptop/AORUS-MASTER-16-AM6H/support) | 10 | BIOS 與驅動程式版本。取自 BZH 頁面，程式會在回答後附上型號與資料日期 |
| 官方硬碟及記憶體相容性列表（[FAQ 4373](https://www.gigabyte.com/tw/Support/Consumer/FAQ/4373)） | 2 | 指名適用三個型號 |
| [FAQ 4327](https://www.gigabyte.com/tw/Support/Consumer/FAQ/4327) | 1 | 安裝 Windows 時找不到硬碟，通用說明 |
| `data/glossary.json` | 13 | **自行撰寫**的技術名詞，非官方資料，標明不是產品規格 |

- 資料於 2026-12-11 以瀏覽器另存。網站會以 403 拒絕程式抓取，因此不繞過其防護；repo 只放裁切後的快照 `data/snapshot/`，可由此重跑解析。
- 特色頁多為宣傳文案，因此整理成 `data/feature_facts.json`。每條都附原文佐證，程式會檢查佐證存在、數字有來源，否則報錯。
- 沒有使用評測、論壇或商城資料。FAQ 1438（2010 年）與 517（2005 年）內容過時或可能誤導，因此不納入。
- 使用手冊（268MB）尚未納入。

### 設計取捨

- **依欄位切塊**：每個欄位就是完整的答案單位，固定字數會切開名稱與數值。
- **精確搜尋**：資料只有數十塊，近似搜尋沒有好處。
- **混合檢索**：規格含大量型號與縮寫，BM25 補足向量對精確字串的弱點。
- **把「官方未提供」也建成資料**：讓拒答有依據可循，而不是只靠模型判斷。
- **不另外載入審查模型**：與檢索、生成共用，節省顯示記憶體。
- **逐段檢查再顯示**：延後第一段文字，換取錯誤內容不會先出現在畫面上。
- **擴充資料幾乎不占顯示記憶體**：每塊向量約 4KB 且放在 RAM；每題仍只取 4 塊，上下文固定 4096 tokens。

## 模型選擇與 VRAM 可行性

單獨測試生成模型（24 題，直接提供正確資料，可用 VRAM 限縮至 3.5GB）：

| 模型 | VRAM | RAM | TTFT | TPS | 正確 |
|---|---|---|---|---|---|
| Qwen3.5-4B Q4_K_M | 2975 MiB | 3181 MiB | 665 ms | 44 | 24/24 |
| Gemma 4 E2B QAT（UD-Q4_K_XL） | 1450 MiB | 1741 MiB | 129 ms | 67 | 23/24 |
| Qwen3.5-2B Q4_K_M | 1444 MiB | 1722 MiB | 278 ms | 84 | 17/24 |

原本以 4GB 為限時選擇 Gemma，因為 Qwen3.5-4B 必須把 embedding 移到 CPU。上限確認為 5GB 後，Qwen3.5-4B 可全部放進顯示卡；兩組驗證題合計 77/78，優於 Gemma 的 73/78，審查判斷也較準，因此改為預設。代價是第一段文字多等約 0.8 秒。題數不多，這個差距不應視為決定性。

**量化**：生成模型使用 4-bit，Gemma 為量化感知訓練版本；embedding 模型（Qwen3-Embedding-0.6B）較小，使用 8-bit。

**驗證方法**：以 `scripts/vram_ballast.py` 占住多餘的顯示記憶體，再執行完整流程。

| 模式 | 只留下的 VRAM | 整體峰值 | 驗證題正確 |
|---|---|---|---|
| 預設（Qwen3.5-4B） | 5119 MiB | 3939 MiB | 77/78，與未限縮時相同 |
| 低顯示記憶體（Gemma） | 4095 MiB | 2286 MiB | 73/78，與未限縮時相同 |

這是在 8GB 顯示卡上的模擬，並未在實體 4GB 或 5GB 顯示卡上測試。預設模式的峰值超過或接近 4GB，4GB 顯示卡請使用 `--low-vram`。

## 評測結果

### 檢索（驗證 40 題）

| 方法 | Hit@1 | Hit@3 | MRR | 延遲 |
|---|---|---|---|---|
| BM25 | 72.5% | 85% | 0.801 | 0.1 ms |
| 向量 | 70% | 95% | 0.813 | 19 ms |
| **混合** | **77.5%** | **97.5%** | **0.855** | 19 ms |

知識庫由 35 塊擴充到 57 塊後，混合檢索的 Hit@3 由 100% 降為 97.5%，是資料變多造成的干擾。embedding 改放 CPU 時延遲約 186 ms。

### 問答與審查

導入審查前後的比較、各項攔截率、對抗式測試與失敗案例，見 [benchmark_moderation.md](benchmark_moderation.md)；政策見 [moderation_policy.md](moderation_policy.md)。

### 典型錯誤

- **審查誤判**（兩種模式）：「Which models have a 175W GPU?」在預設模式被當成詢問其他產品而拒答；「有附贈包包嗎？」在低顯示記憶體模式被當成離題。
- **取錯數值**（Gemma）：問對比度，回答亮度 500nits。長字串包含多個數值時較容易發生。
- **沒有推論**（Gemma）：問 BYH 與 BXH 的螢幕差別，回答沒有提供，正確應為相同。
- **開發期間已修正**：
  - 把系統記憶體 64GB 說成顯示記憶體：標註 VRAM，並檢查型號與數值。
  - 順著「BXH 搭載 RTX 5090」的錯誤前提回答：由程式附上更正。
  - 過濾器把保固網址當成編碼內容，誤刪儲存裝置資料：加入測試。
  - 「連接埠」因包含「連接」而被當成配件問題：加入測試。
- **提示詞越長越差**：加長指示後，小模型會過度拒答，因此採用簡短提示。

## 重現評測

不需要模型或顯示卡：

```powershell
uv run pytest
```

審查評測：

```powershell
uv run python eval_moderation.py --show --ablation
```

| 指令 | 內容 |
|---|---|
| `uv run python scripts/bench_pipeline.py` | 完整流程，審查開關比較 |
| `uv run python scripts/eval_retrieval.py` | 檢索品質與延遲 |
| `uv run python scripts/eval_poisoning.py` | 資料污染測試 |
| `uv run python scripts/bench_models.py` | 生成模型比較（需先以 `scripts/download.py` 下載全部模型） |
| `uv run python scripts/vram_ballast.py --leave 5120` | 模擬顯示記憶體上限，另開視窗執行其他評測 |

加上 `--model gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf` 可評測低顯示記憶體模式；請同時以 `--out` 指定其他檔名，避免覆蓋結果。逐題結果在 `benchmarks/`。

## 限制

- 測試題、同義詞表與規則出自同一位開發者，成績可能偏樂觀。
- 每項評測只執行一次，題數不多，1 至 2 題的差距不應視為顯著。
- 驗證題在開發後期曾多次執行；雖未據此調整規則，但並非完全未見過的題目。
- 不支援多輪對話，每題獨立處理。
- 驅動程式與 BIOS 版本為 2026-12-11 的快照，不會自動更新。
- 只評估了一個 embedding 模型：另外下載的 multilingual-e5-small 轉檔分詞器損壞，因此沒有完成比較。
