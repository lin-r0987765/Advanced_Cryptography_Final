@echo off
chcp 65001 > nul
REM 報告用截圖：偵測沙盒＋即時視覺化（會呼叫 API 跑一題，約 56 次）。截圖存到 results\screens\
cd /d "%~dp0"
python scripts\screenshots.py
echo.
pause
