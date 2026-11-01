@echo off
chcp 65001 >nul
title Generator Kartinok
cd /d "%~dp0"
rem venv: on the drive chosen in the installer (data_dir.txt), otherwise next to app.py
set "PY=%~dp0venv\Scripts\python.exe"
set "IMAGEGEN_DATA="
if exist "%~dp0data_dir.txt" set /p IMAGEGEN_DATA=<"%~dp0data_dir.txt"
if defined IMAGEGEN_DATA if exist "%IMAGEGEN_DATA%\venv\Scripts\python.exe" set "PY=%IMAGEGEN_DATA%\venv\Scripts\python.exe"
"%PY%" app.py
echo.
echo Server stopped.
pause >nul
