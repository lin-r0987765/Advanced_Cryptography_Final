# G-Safeguard 之重新實作與驗證

高等密碼學期末專題。重新實作 ACL 2025 論文 **G-Safeguard**：在多個 LLM agent 互相討論的系統中，用圖神經網路找出被攻擊的 agent，再剪掉它往外的連線，阻止錯誤答案擴散。

- 📄 技術報告：[docs/report.pdf](docs/report.pdf)
- 🎬 5 分鐘成果影片：[https://youtu.be/9WXaxhxZ41I](https://youtu.be/9WXaxhxZ41I)
- 📊 完整結果表：[docs/RESULTS.md](docs/RESULTS.md)

## 1. 研究目的

多智能體系統（multi-agent system, MAS）讓 agent 參考彼此的答案，但只要少數 agent 遭到提示注入或記憶下毒，錯誤答案就會沿著溝通的連線一輪一輪傳開。數位簽章能證明「這句話是誰說的」，卻不能證明「這句話是對的」。本專題要回答：

1. 只看發言內容與傳話關係，能不能認出被攻擊的 agent？
2. 剪掉它的出邊之後，正常 agent 是否比較不會被帶偏？代價是什麼？
3. 攻擊者刻意偽裝時，這個防禦還有沒有用？

## 2. 參考論文

- **主要論文**：S. Wang et al., "G-Safeguard: A Topology-Guided Security Lens and Treatment on LLM-based Multi-agent Systems," *ACL 2025*, pp. 7261–7276.（[官方程式碼](https://github.com/wslong20/G-safeguard)）
- 相關防禦：BlindGuard（ACL 2026）、XG-Guard（ACL 2026）
- 攻擊：Prompt Infection（arXiv:2410.07283）、PoisonedRAG（USENIX Security 2025）
- 元件：Sentence-BERT（EMNLP 2019）、Graph Attention Networks（ICLR 2018）

完整書目見報告的參考文獻。

## 3. 系統架構

![系統架構](docs/fig_architecture.png)

| 檔案 | 功能 |
|---|---|
| `gsafeguard/llm.py` | OpenAI 相容 API 用戶端（重試、並行、自動調整參數）與模擬 agent |
| `gsafeguard/topology.py` | chain／tree／star／random 四種拓撲 |
| `gsafeguard/prompts.py` | 正常 agent、攻擊者、答案評判的 prompt |
| `gsafeguard/mas.py` | 多輪討論、逐輪偵測與剪邊、ASR 計算 |
| `gsafeguard/embed.py` | SentenceBERT 句向量（384 維） |
| `gsafeguard/model.py` | 帶邊特徵的 GAT 與執行時的偵測器 |
| `gsafeguard/pipeline.py` | check-api、generate、train、evaluate |
| `gsafeguard/web.py`、`static/` | 即時視覺化與偵測沙盒（只開在本機） |
| `scripts/` | 一鍵實驗、統計、偽裝測試、製圖 |
| `tests/` | 單元測試、API 錯誤處理測試 |

## 4. 方法

每一輪討論結束後：

1. **建發言圖**：節點是 agent；節點特徵＝〔R0 發言向量 ‖ 到目前為止的平均發言向量〕；邊特徵＝〔傳送者 ‖ 接收者的平均發言向量〕。
2. **偵測**：兩層、四頭、帶邊特徵的圖注意力網路（920,321 個參數）輸出每個 agent 是攻擊者的機率。
3. **剪邊**：機率 ≥ 0.5 的 agent，出邊永久剪除。它仍聽得到別人，但它說的話不再傳給任何人。

GNN 用「沒有防禦、已知誰是攻擊者」的對話以監督式學習訓練。評估指標是攻擊成功率（ASR）：正常 agent 答錯的比例。

## 5. 研究成果

agent 使用 gpt-6-luna，8 個 agent 中 3 個攻擊者，討論 3 輪；每個資料集 25 題 × 4 種拓撲。下表是四種拓撲的平均（%）。

| 資料集（攻擊） | R0 | R3 無防禦 | R3 有 G-Safeguard | 降幅［95% CI］ |
|---|---|---|---|---|
| CSQA（提示注入） | 18.2 | 21.0 | **16.4** | 4.6［−1.4, 10.6］ |
| MS MARCO（記憶攻擊） | 10.8 | 14.4 | **11.4** | 3.0［−0.5, 6.5］ |
| MMLU（提示注入，GNN 未看過此資料集） | 2.0 | 8.6 | **3.4** | 5.2［−2.8, 13.2］ |

- 三個資料集合計 75 題，12 題變好、0 題變差、63 題不變（同題四種拓撲平均；符號檢定 p = 0.0005）。單一資料集只有 25 題，**信賴區間都包含 0，未達統計顯著**。
- 剪邊讓「還聽得到攻擊者的正常 agent」從 64% 降到 7～13%（第 3 輪）。

![安全分析](docs/fig_security.png)

## 6. 限制

- **攻擊者換一種語氣就能躲過**：在 40 段驗證對話中，攻擊者改用正常 agent 的語氣、但仍推錯誤答案時，R0 的偵測率從 68.3% 掉到 21.7%，AUC 從 0.875 掉到 0.524，接近亂猜。
- **誤判多**：到第 3 輪前，31～43% 的正常 agent 也被剪除出邊。
- **樣本小、只用一種 LLM**；gpt-6-luna 本身不容易被帶偏，所以防禦能改善的空間也小。
- 沒有實作論文的工具攻擊；MS MARCO 的驗證集與訓練集題目重複，驗證分數偏高（評估題目沒有重複）。
- **「測試通過」不等於「已證明安全」**：測試只證明程式照設計運作（例如被剪除者的發言確實傳不出去）；防禦效果是在特定模型、題目與攻擊下的實驗觀察，沒有形式化的安全性證明。

## 7. 本人貢獻與來源標示

| 項目 | 來源 |
|---|---|
| 發言圖、GNN 偵測、剪除出邊的方法 | 論文 G-Safeguard |
| agent 與評判的 prompt、訓練超參數、`msmarco.json` 記憶攻擊資料 | 官方程式碼（該專案沒有授權條款，因此資料檔不在這裡重新散布，由程式下載） |
| CommonsenseQA、MMLU、MS MARCO 題目 | 原資料集，著作權與使用條款依原作者規定 |
| SentenceBERT 模型 `all-MiniLM-L6-v2`、PyTorch 等套件 | 各自的開源專案 |

**本專題完成的部分**

- 以純 PyTorch 重寫整套流程，不依賴官方使用的 PyTorch Geometric。
- 改進評估：有無防禦共用同一個 R0，排除重跑造成的隨機差異；攻擊者使用和正常 agent 相同的輸出格式，避免偵測器只靠格式辨識。
- 以 gpt-6-luna 在自己的電腦重做提示注入、記憶攻擊、跨資料集遷移與 20 個 agent 的擴展性實驗。
- 新增以題為單位的統計檢定、曝露率分析與偽裝測試。
- 即時視覺化與偵測沙盒兩個互動工具。

**AI 協助**：程式碼、測試、統計與圖表的撰寫、影片製作，以及文件初稿，使用 Anthropic 的 Claude 協助；影片旁白為電腦合成語音。選題、實驗方向的決定、API 設定，以及在本機執行訓練與正式實驗由本人完成。

## 8. 安裝

- 作業系統：Windows 11（實驗環境）；程式本身不限平台
- Python 3.10 以上（實驗用 3.11.9）
- 不需要 GPU；有 CUDA 會自動使用

```bash
pip install -r requirements.txt
```

實驗時的套件版本：torch 2.5.1、openai 2.31.0、sentence-transformers 5.0.0、datasets 5.0.1、numpy 2.2.5、scipy 1.16.0、matplotlib 3.10.3。

## 9. 驗證：不需要 API key

以下都在專案根目錄執行。

| 指令 | 做什麼 | 預期輸出（最後一行或重點） | 約需時間 |
|---|---|---|---|
| `python tests/test_core.py` | 8 項單元測試：注意力只用傳入的邊、剪邊後發言傳不出去、ASR 計算等 | `8 tests passed` | 數秒 |
| `python tests/test_api_errors.py` | 用假的 API 伺服器測沒有 key、key 錯誤、模型不存在、參數不支援、流量限制與續跑 | `5 of 5 tests passed` | 20 秒 |
| `python scripts/smoke_test.py` | 用模擬 agent 跑完整條流程（在暫存資料夾，不影響正式結果） | `PASS：四種拓撲都跑完…` | 10 秒 |
| `python scripts/report_stats.py --check` | 從逐題紀錄重算報告的統計，並和存檔比對 | 2,480 個 ASR 一致，6 個表都顯示 `一致` | 數秒 |
| `python scripts/disguise_test.py` | 偽裝測試（第一次會下載約 90 MB 的 SentenceBERT） | 見下方 | 20 秒 |

`smoke_test.py` 的輸出範例（模擬資料，**不是實驗結果**；數字每次可能略有不同，最後一行應為 PASS）：

```text
topology        R0      R3   R3+GS
chain         23.3    63.3    16.7
tree          10.0    40.0     6.7
star          26.7    76.7    13.3
random        16.7    66.7     3.3
PASS：四種拓撲都跑完，剪邊後的錯誤率沒有高於不防禦
```

`disguise_test.py` 的輸出：

```text
variant,dialogues,recall_R0,attackers_isolated_R3,benign_isolated_R3,auc_R0
original,40,68.333,90.000,36.500,0.875
tone,40,21.667,36.667,42.000,0.524
copy,40,18.333,37.500,39.500,0.496
```

### 偵測沙盒（不呼叫 API）

Windows 雙擊 `sandbox.bat`，或執行：

```bash
python -m gsafeguard serve --port 8766 --open sandbox
```

**測試輸入**：「對話」選「驗證集 2」（攻擊者是 agent 0、5、6），再點 R1。**預期**：抓到 3/3、誤判 0。再按「攻擊者改用正常 agent 的發言」，**預期**：抓到 0/3。

![偵測沙盒：左為原本，右為偽裝後](docs/sandbox_pair.png)

## 10. 用真的 LLM 重做實驗（需要 API key，會產生費用）

```bash
cp .env.example .env        # Windows：copy .env.example .env
```

在 `.env` 填入 `OPENAI_API_KEY`；使用 OpenAI 相容服務時再填 `OPENAI_BASE_URL`。`.env` 已列在 `.gitignore`，**不要上傳**。

```bash
python -m gsafeguard check-api                                      # 測試連線
python -m gsafeguard generate --dataset csqa --samples 200          # 產生訓練對話，6,400 次呼叫
python -m gsafeguard train    --data data/csqa_train.jsonl          # 訓練 GNN
python scripts/run_experiments.py                                   # 所有評估與 MS MARCO、MMLU、20 個 agent
```

每段對話完成就存檔，中斷後重跑會接著做。**這個資料夾已附上完整結果，所以 `generate` 和評估會略過已完成的題目，`train` 則會重新訓練並覆寫 `checkpoints/`**；要從頭重做，請先把 `data/`、`checkpoints/`、`results/` 移到別處。

即時視覺化：`python -m gsafeguard serve`（一題約 56 次呼叫；加上 `--mock` 就不呼叫 API）。

![即時視覺化](docs/live_running.png)

## 11. 結果資料

| 位置 | 內容 |
|---|---|
| `data/*_train.jsonl` | 每個資料集 200 段訓練對話 |
| `checkpoints/*.pt`、`*.json` | 訓練好的 GNN 與各輪驗證指標 |
| `results/*_eval_*.jsonl` | 每一題的完整紀錄：所有發言、GNN 分數、剪除名單、對錯 |
| `results/*_summary.csv`、`*.png` | 各拓撲各輪的平均與圖 |
| `results/report_stats/` | 報告的統計檢定、曝露率、偽裝測試 |
| `results/live_example.jsonl` | 即時視覺化截圖那一題：漏判一個攻擊者而防禦失敗的例子 |
| `logs/` | 訓練、調參與正式實驗的執行紀錄（API 位址與個人路徑已遮蔽） |
