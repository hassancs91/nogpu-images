@echo off
rem The timing test of NoGPU Images: how long does this PC need for a picture? Double-click.
rem Close other programs first. It needs the model, so start setup-and-run.cmd once before.
title NoGPU Images timing test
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
"%~dp0.venv\Scripts\python.exe" -m nogpu_images.benchmark %*
echo.
pause
