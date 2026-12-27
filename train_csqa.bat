@echo off
chcp 65001 > nul
REM 一鍵訓練 CSQA：check-api -> generate 60 段 -> train。中斷後重跑會接著做。
cd /d "%~dp0"
python scripts\train_csqa.py
echo.
pause
