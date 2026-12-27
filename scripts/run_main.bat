@echo off
chcp 65001 > nul
REM 正式實驗（Windows）。在專案根目錄執行：scripts\run_main.bat
REM 每一步都可以中斷後重跑，已完成的對話不會重做。
python -m gsafeguard check-api || exit /b 1

REM 1) Prompt injection：CommonsenseQA（論文 Table 1 的 PI / CSQA）
python -m gsafeguard generate  --dataset csqa --samples 200 || exit /b 1
python -m gsafeguard train     --data data/csqa_train.jsonl || exit /b 1
python -m gsafeguard evaluate  --dataset csqa --checkpoint checkpoints/csqa.pt --samples 25 || exit /b 1

REM 2) Memory attack：MS MARCO + PoisonedRAG 毒化段落（論文 Table 1 的 MA）
python -m gsafeguard generate  --dataset msmarco --samples 200 || exit /b 1
python -m gsafeguard train     --data data/msmarco_train.jsonl || exit /b 1
python -m gsafeguard evaluate  --dataset msmarco --checkpoint checkpoints/msmarco.pt --samples 25 || exit /b 1

REM 3)（選做）遷移：用 CSQA 訓練的 GNN 直接防 MMLU
python -m gsafeguard evaluate  --dataset mmlu --checkpoint checkpoints/csqa.pt --samples 25 || exit /b 1

REM 4)（選做）擴展性：8 個 agent 訓練的 GNN 直接用在 20 個 agent
python -m gsafeguard evaluate  --dataset msmarco --checkpoint checkpoints/msmarco.pt --agents 20 --attackers 5 --topologies random --samples 10
