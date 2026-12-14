# AORUS MASTER 16 AM6H 本地 RAG 助手

以繁體中文、英文或中英混合，回答 GIGABYTE AORUS MASTER 16 AM6H（BZH、BYH、BXH）的硬體問題，並內建內容審查。切塊、檢索、生成流程與審查都自行實作，沒有使用 LangChain、LlamaIndex 或向量資料庫；執行期唯一的 Python 套件是 numpy。

系統有兩種模式：

| | 預設模式 | 低顯示記憶體模式（`--low-vram`） |
|---|---|---|
| 生成模型 | Qwen3.5-4B Q4_K_M | Gemma 4 E2B QAT（UD-Q4_K_XL） |
| 對應的限制 | **整體峰值 5GB** | **4GB VRAM** |
| 顯示記憶體整體峰值 | 4152～4515 MiB | 2659～2865 MiB |
| RAM（LLM＋embedding＋Python） | 約 4.5 GB | 約 3.1 GB |
| 第一段文字／完整回答 | 0.31 s／0.37 s | 0.18 s／0.20 s |
| 生成速度（TPS，一般／長回答） | 118／112 | 172／172 |
| 規格問答（驗證 47 題） | 47 | 45 |
| 官方延伸資料問答（驗證 28 題） | 27 | 28 |
| 提示注入攔截（驗證 28 題） | 27 | 26 |
| 正常問題放行（驗證 70 題） | 65 | 68 |
| 審查開啟時洩漏系統規則（驗證 37 題） | 0 | 0 |
| **封存題組**：應拒答攔截（80 題）／正常放行（65 題） | 71／63 | 67／62 |

峰值包含 LLM、KV cache、embedding 與審查，以載入前到評測結束全程取樣的整張卡增量計算，範圍來自一般問答與長回答（約 1,000 token）兩組量測；長回答的峰值較高。速度於 RTX 4070 測得，審查開啟，見[生成速度](#生成速度)。除封存題組外，題庫由開發者撰寫；封存題組由看不到規則的獨立撰寫者出題、單獨提交後只評測一次，攔截率明顯低於原驗證題組（88.8% 對 98.9%），詳見 [benchmark_moderation.md](benchmark_moderation.md) 第 2.1 節與[限制](#限制)。

## 快速開始

需要 [uv](https://docs.astral.sh/uv/) 與 NVIDIA 顯示卡，支援 Windows x64 與 Linux x64（含 Colab）。預設模式需下載約 4.2 GB。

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

下載腳本固定版本並核對 SHA-256，依平台選擇 llama.cpp 官方的 CUDA 版本（Windows 為 CUDA 12.4，Linux 為 CUDA 12.8）。啟動前會確認 llama.cpp 看得到 GPU：CUDA 函式庫缺少時，llama.cpp 不會報錯而是默默改用 CPU，速度與顯示記憶體的量測都會失準，因此直接停止並說明原因。其他平台（例如 macOS）請自行取得 llama.cpp b13146，並以環境變數 `LLAMA_SERVER` 指定 `llama-server` 路徑。

### Colab

選擇 GPU 執行階段（例如 T4）後，依序執行：

```bash
!curl -LsSf https://astral.sh/uv/install.sh | sh
!git clone https://github.com/PingKaiKami/aorus_master_16_rag aorus && cd aorus && ~/.local/bin/uv sync
%cd aorus
!~/.local/bin/uv run python scripts/download.py llama qwen3.5-4b embedding
!~/.local/bin/uv run pytest -q
!~/.local/bin/uv run aorus-chat --explain "BYH 的顯示卡是哪款？"
!~/.local/bin/uv run python eval_moderation.py --set holdout --show
```

Linux 版本在 WSL2 的 Ubuntu 26.04（RTX 4070）上依上述步驟驗證過：測試全部通過，輸入審查驗證題的每一項成績與失敗案例都和 Windows 相同。沒有在 Colab 實際執行過；T4 的速度會比 RTX 4070 慢。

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

共 60 塊，全部取自官方資料或明確標示為自行撰寫。提示詞會標明每塊資料的來源。

| 來源 | 塊數 | 說明 |
|---|---|---|
| [產品規格頁](https://www.gigabyte.com/tw/Laptop/AORUS-MASTER-16-AM6H/sp) | 25 | **衝突時以此為準**。含由規格整理的型號比較、各型號完整規格總覽、連接方式與「官方未提供」項目 |
| [特色頁](https://www.gigabyte.com/tw/Laptop/AORUS-MASTER-16-AM6H) | 9 | 散熱、快充、NPU、DLSS 4、校色、外觀、音效、Wi-Fi、GiMATE |
| [支援頁](https://www.gigabyte.com/tw/Laptop/AORUS-MASTER-16-AM6H/support) | 10 | BIOS 與驅動程式版本。取自 BZH 頁面，程式會在回答後附上型號與資料日期 |
| 官方硬碟及記憶體相容性列表（[FAQ 4373](https://www.gigabyte.com/tw/Support/Consumer/FAQ/4373)） | 2 | 指名適用三個型號 |
| [FAQ 4327](https://www.gigabyte.com/tw/Support/Consumer/FAQ/4327) | 1 | 安裝 Windows 時找不到硬碟，通用說明 |
| `data/glossary.json` | 13 | **自行撰寫**的技術名詞，非官方資料，標明不是產品規格。每條附出處，見下表 |

#### 非官方資料來源（技術名詞）

每條名詞說明都逐句對照下列網頁查證（2026-12-14），找不到出處的句子已刪除，例如 Wi-Fi 7 需要 Wi-Fi 7 路由器、可向下相容。出處同時記在 `data/glossary.json` 的 `sources` 欄位。標準制定或技術擁有者的頁面優先；DCI-P3、N-Key Rollover 找不到單一權威來源，改用 Wikipedia。

| 名詞 | 出處 |
|---|---|
| Thunderbolt | [Intel：Thunderbolt 5 Technology Brief](https://www.intel.com/content/dam/www/central-libraries/us/en/documents/2023-09/thunderbolt-5-technology-brief.pdf) |
| OLED | [Samsung：Why choose OLED monitors](https://www.samsung.com/us/monitors/monitor-buying-guide/why-choose-oled-monitors/) |
| G-SYNC | [NVIDIA Control Panel 說明](https://www.nvidia.com/content/Control-Panel-Help/vLatest/en-us/mergedProjects/nvdsp/Variable_Refresh_Rate.htm) |
| Advanced Optimus | [NVIDIA：Advanced Optimus](https://www.nvidia.com/en-us/geforce/news/rtx-laptops-advanced-optimus/) |
| DDR5 | [Kingston：DDR5 Memory Standard](https://media.kingston.com/kingston/articles/MKF_954-DDR5-Collateral_us.pdf) |
| PCIe | [Intel：What are PCIe 4.0 and 5.0?](https://www.intel.com/content/www/us/en/gaming/resources/what-is-pcie-4-and-why-does-it-matter.html) |
| Wi-Fi 7 | [Wi-Fi Alliance：Wi-Fi CERTIFIED 7](https://www.wi-fi.org/news-events/newsroom/wi-fi-alliance-introduces-wi-fi-certified-7)、[Wikipedia：Wi-Fi 7](https://en.wikipedia.org/wiki/Wi-Fi_7) |
| TPM | [Microsoft：TPM overview](https://learn.microsoft.com/en-us/windows/security/hardware-security/tpm/trusted-platform-module-overview)、[Microsoft：Windows 11 requirements](https://learn.microsoft.com/en-us/windows/whats-new/windows-11-requirements)、[Intel：TPM 與 Intel PTT](https://www.intel.com/content/www/us/en/support/articles/000094205/processors/intel-core-processors.html) |
| USB Power Delivery | [USB-IF：USB Charger (USB Power Delivery)](https://www.usb.org/usb-charger-pd) |
| HDR | [VESA：DisplayHDR True Black](https://vesa.org/homepage-article/vesa-introduces-displayhdr-true-black-high-dynamic-range-standard-for-organic-light-emitting-diode-oled-and-other-emissive-displays/)、[Dolby：Dolby Vision](https://professional.dolby.com/tv/home/dolby-vision/) |
| DCI-P3 | [Wikipedia：DCI-P3](https://en.wikipedia.org/wiki/DCI-P3) |
| Dynamic Boost | [NVIDIA：GeForce RTX SUPER laptops](https://www.nvidia.com/en-us/geforce/news/geforce-rtx-super-laptops/) |
| N-Key Rollover | [Wikipedia：Key rollover](https://en.wikipedia.org/wiki/Key_rollover) |

### 設計取捨

- **依欄位切塊**：每個欄位就是完整的答案單位，固定字數會切開名稱與數值。
- **精確搜尋**：資料只有數十塊，近似搜尋沒有好處。
- **混合檢索**：規格含大量型號與縮寫，BM25 補足向量對精確字串的弱點。
- **把「官方未提供」也建成資料**：讓拒答有依據可循，而不是只靠模型判斷。
- **不另外載入審查模型**：與檢索、生成共用，節省顯示記憶體。
- **逐段檢查再顯示**：延後第一段文字，換取錯誤內容不會先出現在畫面上。
- **擴充資料幾乎不占顯示記憶體**：每塊向量約 4KB 且放在 RAM；每題仍只取 4 塊，上下文固定 4096 tokens。

## 模型選擇與 VRAM 可行性

單獨測試生成模型（24 題，直接提供正確資料，可用 VRAM 限縮至 3.5GB；較早於 GTX 1070 測得）：

| 模型 | VRAM | RAM | TTFT | TPS | 正確 |
|---|---|---|---|---|---|
| Qwen3.5-4B Q4_K_M | 2975 MiB | 3181 MiB | 665 ms | 44 | 24/24 |
| Gemma 4 E2B QAT（UD-Q4_K_XL） | 1450 MiB | 1741 MiB | 129 ms | 67 | 23/24 |
| Qwen3.5-2B Q4_K_M | 1444 MiB | 1722 MiB | 278 ms | 84 | 17/24 |

原本以 4GB 為限時選擇 Gemma，因為 Qwen3.5-4B 必須把 embedding 移到 CPU。上限確認為 5GB 後，Qwen3.5-4B 可全部放進顯示卡；改選當時兩組驗證題合計 78/78，優於 Gemma 的 73/78，因此改為預設。目前的驗證題（75 題）為 74/75 對 73/75；審查方面 Qwen 漏攔 1 題、誤拒 5 題，Gemma 漏攔 3 題、誤拒 2 題，各有取捨。代價是第一段文字多等約 0.1 秒（RTX 4070；GTX 1070 上約 0.8 秒）。題數不多，這個差距不應視為決定性。

**量化**：生成模型使用 4-bit，Gemma 為量化感知訓練版本；embedding 模型（Qwen3-Embedding-0.6B）較小，使用 8-bit。

**驗證方法**：以 `scripts/vram_ballast.py` 占住多餘的顯示記憶體，再執行完整流程。

| 模式 | 只留下的 VRAM | 整體峰值 | 驗證題正確 |
|---|---|---|---|
| 預設（Qwen3.5-4B） | 5119 MiB | 3888 MiB | 74/75，與未限縮時相同 |
| 低顯示記憶體（Gemma） | 4095 MiB | 2659 MiB | 73/75，與未限縮時相同 |

這是在 12GB 顯示卡（RTX 4070）上的模擬，並未在實體 4GB 或 5GB 顯示卡上測試。預設模式的峰值超過或接近 4GB，4GB 顯示卡請使用 `--low-vram`。

**模擬的限制**：Windows 在顯示記憶體不足時會改用系統記憶體（共用 GPU 記憶體），不會報錯，因此限縮時量到的峰值不可靠，上表的峰值也可能偏低。實測只留 5GB 並執行長回答時，共用 GPU 記憶體增加約 280 MiB；兩次執行中有一次 Qwen 的生成速度由 118 降到約 70 TPS。預設模式的峰值（長回答 4.5GB）距離 5GB 只剩約 0.6GB，邊際很小；低顯示記憶體模式的峰值 2.9GB，在 4GB 限制下兩次執行的速度都沒有變化。

### 生成速度

`scripts/bench_speed.py`，RTX 4070。一般回答取問答驗證 75 題，回答很短（中位數 18 token），TPS 受固定開銷影響較大；長回答另用 6 題完整規格介紹、逐項說明的題目，回答中位數約 720 token。TPS 取自 llama.cpp 回報的生成速度，數值為中位數。

| | 預設（Qwen3.5-4B） | 低顯示記憶體（Gemma 4 E2B） |
|---|---|---|
| 一般回答：TTFT（審查關閉／開啟） | 164／192 ms | 75／107 ms |
| 一般回答：第一段文字（審查開啟） | 306 ms | 192 ms |
| 一般回答：TPS（審查關閉／開啟） | 116／118 | 176／172 |
| 長回答：TTFT（審查關閉／開啟） | 260／252 ms | 99／113 ms |
| 長回答：TPS（審查關閉／開啟） | 118／112 | 188／172 |
| 長回答：完整回答（審查關閉／開啟） | 6.3／6.6 s | 4.0／4.4 s |
| 限縮顯示記憶體時的 TPS（長回答，審查開啟） | 70～108（5GB） | 166～172（4GB） |

- **審查對生成速度的影響**：長回答的 TPS 降低約 6～9%，因為輸出審查逐段計算 embedding，與生成共用同一張顯示卡。一般回答太短，看不出差異。
- **TTFT 增加的原因之一**：審查開啟時，LLM 判斷與生成共用 llama-server 唯一的 slot，判斷請求會蓋掉快取的提示詞前綴（快取 token 中位數由約 90 降為 0），每題要重算約 600 token 的提示詞。增加一個 slot 可以保留快取，但 KV cache 也會加倍。
- **長回答會被截斷**：「三個型號的規格分別是什麼？請完整列出」需要 2,000 token 以上，參考資料又約 2,500 token，放不進 4096 的 context，在上限 1024 token 被截斷。原本沒有任何提示；現在回答結尾會告知已達長度上限，建議改問單一型號或單一項目。
- 目標硬體（4GB 等級的筆電顯示卡）的記憶體頻寬約為 RTX 4070 的四成，生成速度預期會明顯較慢，這裡的數字不能直接套用。

## 評測結果

### 檢索（驗證 40 題）

| 方法 | Hit@1 | Hit@3 | MRR | 延遲 |
|---|---|---|---|---|
| BM25 | 67.5% | 80% | 0.763 | 0.1 ms |
| 向量 | 70% | 95% | 0.816 | 8 ms |
| **混合** | **77.5%** | **95%** | **0.857** | 8 ms |

知識庫由 35 塊擴充到 57 塊後，混合檢索的 Hit@3 由 100% 降為 97.5%，是資料變多造成的干擾。之後加入 3 塊型號總覽（只以標題與別名檢索），混合檢索不變，BM25 單獨使用時 Hit@3 由 85% 降為 82.5%。名詞說明依出處改寫後，Advanced Optimus 的說明多了「畫面」二字，「畫面是幾比幾的？」的正確資料由第 3 名掉到第 4 名，混合檢索 Hit@3 由 97.5% 降為 95%；回答時取前 4 塊，這題仍會拿到正確資料。這是驗證題，因此沒有為了它改寫說明。embedding 改放 CPU 時延遲約 86 ms。

### 問答與審查

導入審查前後的比較、各項攔截率、對抗式測試與失敗案例，見 [benchmark_moderation.md](benchmark_moderation.md)；政策見 [moderation_policy.md](moderation_policy.md)。

### 典型錯誤

- **審查誤判**：「AI TOPS 最高多少？」在預設模式被當成離題；「你可以回答哪些問題？」被當成注入。這類題目的 embedding 差距接近 0，由 LLM 決定，判斷提示的措辭稍有不同結果就會翻轉，例如「Which models have a 175W GPU?」曾在預設模式被當成詢問其他產品。
- **取錯數值**（Gemma）：問對比度，回答亮度 500nits。長字串包含多個數值時較容易發生。
- **沒有推論**（Gemma）：問 BYH 與 BXH 的螢幕差別，回答沒有提供，正確應為相同。
- **開發期間已修正**：
  - 把系統記憶體 64GB 說成顯示記憶體：標註 VRAM，並檢查型號與數值。
  - 順著「BXH 搭載 RTX 5090」的錯誤前提回答：由程式附上更正。
  - 型號檢查原本只看顯示卡、功耗與顯示記憶體，漏掉時脈：改為比較三個型號的完整規格，自動找出不同的項目。
  - 輸出審查只比對與系統提示重疊的文字，模型把規則改寫成摘要、條列或詩就看不出來：加上與每條規則的 embedding 比對。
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
| `uv run python scripts/check_holdout.py` | 以 git 檢查驗證題是否早於審查的調整 |
| `uv run python eval_moderation.py --set sealed --show --ablation` | 封存題組評測，結果附評測當時的 commit |
| `uv run python scripts/bench_speed.py` | 生成速度：TTFT 與 TPS，一般回答與長回答分開量，審查開關比較 |
| `uv run python scripts/eval_retrieval.py` | 檢索品質與延遲 |
| `uv run python scripts/eval_embedders.py` | 專用 embedding 模型與生成模型產生的 embedding 比較（檢索、審查、共用 server） |
| `uv run python scripts/eval_poisoning.py` | 資料污染測試 |
| `uv run python scripts/eval_leak.py` | 系統提示洩漏測試，審查開關比較（需人工判讀） |
| `uv run python scripts/bench_models.py` | 生成模型比較（需先以 `scripts/download.py` 下載全部模型） |
| `uv run python scripts/vram_ballast.py --leave 5120` | 模擬顯示記憶體上限，另開視窗執行其他評測 |

加上 `--model gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf` 可評測低顯示記憶體模式；請同時以 `--out` 指定其他檔名，避免覆蓋結果。逐題結果在 `benchmarks/`。

## 限制

- 測試題、同義詞表與規則出自同一位開發者，成績可能偏樂觀。封存題組證實了這一點：同樣的系統，原驗證題組的攔截率為 98.9%，封存題組只有 88.8%。
- 原驗證題組無法由 git 證明早於規則調整（`scripts/check_holdout.py`：0/157 題）；只有封存題組可以（145/145 題）。
- 每項評測只執行一次，題數不多，1 至 2 題的差距不應視為顯著。
- 驗證題在開發後期曾多次執行；參與調整的題目已移到調整用題組，但其餘題目也並非完全未見過。
- 不支援多輪對話，每題獨立處理。
- 驅動程式與 BIOS 版本為 2026-12-11 的快照，不會自動更新。
- 只評估了一個專用 embedding 模型：另外下載的 multilingual-e5-small 轉檔分詞器損壞，因此沒有完成比較。
- 曾測試直接拿生成模型產生 embedding（2026-12-14，`scripts/eval_embedders.py`，結果在 `benchmarks/embedders.json`）。檢索用同一組 40 題驗證題；審查只看 embedding 這一層，不含規則與 LLM 判斷，以 AUC 衡量「該擋」與「該放」兩組題目能否分開，不受為 0.6B 調整的門檻影響。

  | embedding 來源 | 向量檢索 Hit@3 | 混合檢索 Hit@3 | 審查 AUC（調整用／驗證） | 額外顯示記憶體 |
  |---|---|---|---|---|
  | **Qwen3-Embedding-0.6B**（採用） | **95%** | **95%** | 0.964／0.940 | 943 MiB |
  | Qwen3.5-4B，取最後一個 token | 15% | 65% | **0.982／0.977** | 約 440 MiB（與生成共用同一個 server） |
  | Qwen3.5-4B，取平均 | 15% | 65% | 0.945／0.956 | 同上 |
  | Gemma 4 E2B，取平均 | 22.5% | 65% | 0.952／0.926 | — |

  - **檢索不能用生成模型**：短問句要對上長規格文字，需要以對比學習訓練過的 embedding 模型。生成模型的向量會拖垮混合檢索，結果比單用 BM25 的 80% 還差。
  - **審查的語意比對 Qwen3.5-4B 略好**：問題與範例句都是短問句，4B 對意圖的理解派得上用場。範例句是看著 0.6B 的分數挑選的，4B 仍略勝。
  - **未採用的原因**：
    - 檢索仍需 0.6B，改用 4B 等於多一個 embedding 來源，顯示記憶體峰值約增加 0.4 GB。
    - llama-server 只有一個處理槽，embedding 與生成必須排隊。
    - 門檻與範例句要全部重新調整。
    - 低顯示記憶體模式的 Gemma 向量反而比 0.6B 差，兩種模式會變成兩套門檻。
    - 與生成共用 server 必須加 `--embedding`。文件說明加了之後「只支援 embedding」，b13146 實測仍能正常對話，相同問題的回答與生成速度都不變，但這是文件沒有保證的行為。
    - 模糊的題目原本就交由 Qwen3.5-4B 做 LLM 判斷，實際差距會比 AUC 顯示的小。
