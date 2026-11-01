@echo off
chcp 65001 >nul
title Ustanovka - Generator Kartinok
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
echo.
echo Press any key to close.
pause >nul
