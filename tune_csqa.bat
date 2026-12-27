@echo off
chcp 65001 > nul
REM 一鍵調參：用同一份 200 段資料比較 8 組 GNN 超參數，最好的一組複製成 checkpoints\csqa.pt
cd /d "%~dp0"
python scripts\tune_csqa.py
echo.
pause
