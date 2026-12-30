@echo off
rem NoGPU Images: double-click this file.
rem The first time it prepares itself (Python and packages, inside this folder), then it
rem opens the app in your browser. Nothing is installed in Windows.
title NoGPU Images
cd /d "%~dp0"
set "PYTHONPATH="
set "PYTHONHOME="
rem PowerShell 7 leaves its own module path here, and the PowerShell of Windows then loses commands.
set "PSModulePath="
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\setup.ps1"
if errorlevel 1 (
  echo.
  pause
  exit /b 1
)
echo.
echo Starting NoGPU Images. The page opens in your browser.
echo The first start downloads the model, about 3.4 GB. Wait until the page says Ready.
echo Keep this window open. Close it to stop the app.
echo.
"%~dp0.venv\Scripts\python.exe" -m nogpu_images %*
echo.
pause
