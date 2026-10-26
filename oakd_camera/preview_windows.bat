@echo off
REM Double-click to start the OAK-D live preview (q to quit, s to save a snapshot).
cd /d "%~dp0"
python oakd_view.py %*
if errorlevel 1 pause
