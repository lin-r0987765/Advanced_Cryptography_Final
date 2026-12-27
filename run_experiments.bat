@echo off
chcp 65001 > nul
REM 一鍵跑完報告要的實驗：CSQA 評估 -> MS MARCO 生成/訓練/評估/擴展性 -> MMLU 遷移。中斷後重跑會接著做。
cd /d "%~dp0"
python scripts\run_experiments.py
echo.
pause
