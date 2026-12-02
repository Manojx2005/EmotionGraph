@echo off
cd /d "%~dp0"
echo Starting MediaPipe Face Landmarker Web Studio on http://localhost:3000 ...
start "" "http://localhost:3000"
node server.js
pause
