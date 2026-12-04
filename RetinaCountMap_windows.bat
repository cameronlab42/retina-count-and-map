@echo off
REM Double-click this file on Windows to start Retina Count and Map.
REM The first time, it sets up its own Python environment (needs an internet connection, about 3 minutes).
setlocal
cd /d "%~dp0"
set "VPY=.venv\Scripts\python.exe"
set "CHECK=import numpy, scipy, sklearn, skimage, tifffile, PIL, triangle, PySide6, pylibCZIrw, readlif"
if exist "%VPY%" (
  "%VPY%" -c "%CHECK%" >nul 2>nul
  if not errorlevel 1 goto run
  echo Adding the libraries this version needs...
  "%VPY%" -m pip install --only-binary=:all: -r requirements.txt
  "%VPY%" -c "%CHECK%" >nul 2>nul
  if not errorlevel 1 goto run
  echo The Python environment here is incomplete - setting it up again...
  rmdir /s /q .venv
)
where py >nul 2>nul
if errorlevel 1 (
  echo Retina Count and Map needs Python 3.13 from https://www.python.org/downloads/windows/ - tick "Add python.exe to PATH" when installing.
  start https://www.python.org/downloads/windows/
  pause
  exit /b 1
)
echo Setting up Retina Count and Map ^(first run only^)...
REM The newest Python is often too new for the scientific libraries (no ready-made builds), so try
REM the versions they support, one after the other, until one installs completely.
set "DONE="
call :trythem
if not defined DONE (
  echo Installing Python 3.13 ^(about 1 minute^)...
  py install --yes 3.13
  call :trythem
)
if not defined DONE (
  echo.
  echo Setup did not work with any Python on this PC - see the messages above.
  echo You can install Python 3.13 ^(64-bit^) from https://www.python.org/downloads/windows/
  echo and double-click this file again.
  pause
  exit /b 1
)
:run
start "" ".venv\Scripts\pythonw.exe" -m rcmap
exit /b 0

:trythem
for %%V in (3.13 3.12 3.11 3.14) do (
  if not defined DONE call :try %%V
)
exit /b 0

:try
set "PYEXE="
for /f "delims=" %%P in ('py -%1 -c "import sys; print(sys.executable)" 2^>nul') do (
  if exist "%%P" set "PYEXE=%%P"
)
if not defined PYEXE exit /b 0
echo Trying Python %1 ...
if exist .venv rmdir /s /q .venv
"%PYEXE%" -m venv .venv
if errorlevel 1 exit /b 0
"%VPY%" -m pip install --upgrade pip
"%VPY%" -m pip install --only-binary=:all: -r requirements.txt
if errorlevel 1 (
  echo Python %1 did not work - trying the next one...
  rmdir /s /q .venv
  exit /b 0
)
set "DONE=1"
exit /b 0
