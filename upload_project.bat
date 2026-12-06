@echo off
title PhreshPhish Project Upload
echo ==========================================
echo   PhreshPhish - Upload Project to GitHub
echo ==========================================
echo.
echo Create an empty GitHub repository before continuing.
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0upload_project.ps1"
echo.
pause
