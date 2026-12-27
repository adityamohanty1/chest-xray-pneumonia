@echo off
rem Double-click me. Installs everything into this folder, then runs a self-test on fake images.
cd /d "%~dp0"
set PY=py -3
%PY% --version >nul 2>&1 || set PY=python
%PY% -c "import sys; sys.exit(sys.version_info < (3,10))" >nul 2>&1
if errorlevel 1 (
  echo Python 3.10 or newer was not found. Install 64-bit Python from python.org,
  echo tick "Add python.exe to PATH", then run this again.
  pause
  exit /b 1
)
if not exist venv\Scripts\python.exe %PY% -m venv venv

set KIND=cpu
nvidia-smi >nul 2>&1 && set KIND=cu126
nvidia-smi -L 2>nul | findstr /C:"RTX 50" >nul && set KIND=cu130
echo Installing PyTorch (%KIND%). This is a large download.
venv\Scripts\python -m pip install --upgrade pip
venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/%KIND%
if errorlevel 1 goto failed
venv\Scripts\python -m pip install -r requirements.txt
if errorlevel 1 goto failed
venv\Scripts\python pneumonia_model.py demo
if errorlevel 1 goto failed
echo.
echo Setup finished. Double-click start_app.bat to try the app.
echo To train on real X-rays, see README.md.
pause
exit /b 0

:failed
echo.
echo Something failed. The lines above say why.
pause
exit /b 1
