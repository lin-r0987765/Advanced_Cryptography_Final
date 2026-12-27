@echo off
chcp 65001 > nul
REM 補到 200 段對話 -> 重新訓練。已完成的對話不會重做，中斷後重跑會接著做。
cd /d "%~dp0"
set GS_TRAIN_SAMPLES=200
set GS_TRAIN_PARALLEL=8
python scripts\train_csqa.py
echo.
pause
