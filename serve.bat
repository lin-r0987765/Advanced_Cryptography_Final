@echo off
chcp 65001 > nul
REM 開啟 G-Safeguard 即時視覺化：瀏覽器會自動打開 http://127.0.0.1:8765 。關掉這個視窗就會停止。
cd /d "%~dp0"
python -m gsafeguard serve
echo.
pause
