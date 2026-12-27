@echo off
chcp 65001 > nul
REM 開啟 G-Safeguard 偵測沙盒（不呼叫 API）：瀏覽器會打開 http://127.0.0.1:8766/sandbox 。關掉這個視窗就會停止。
cd /d "%~dp0"
python -m gsafeguard serve --port 8766 --open sandbox
echo.
pause
