@echo off
setlocal
rem =====================================================================
rem  setup_env.cmd  -  one-time setup of this project's Python environment
rem
rem  What it does, in order:
rem    1. Finds a real Python (3.11 to 3.14) on this PC.
rem    2. Creates a private environment in the .venv folder.
rem    3. Installs GPU-enabled PyTorch and torchvision into it.
rem    4. Installs the other packages listed in requirements.txt.
rem    5. Registers this project's own code (the uavcount folder).
rem    6. Writes requirements-lock.txt: the exact versions installed.
rem    7. Runs scripts\check_env.py to prove PyTorch can use the GPU.
rem
rem  Safe to run again: it reuses .venv if it already exists.
rem  Usage:   .\setup_env.cmd
rem           .\setup_env.cmd "C:\full\path\to\python.exe"   (optional)
rem =====================================================================

cd /d "%~dp0"
if not exist logs mkdir logs

rem ---- 1. Find Python -------------------------------------------------
rem Each candidate is asked to run a one-line program that exits with
rem code 42. The Microsoft Store placeholder named "python" cannot do
rem that, so it is skipped instead of being mistaken for a real Python.
set "PY="
set "TEST=import sys; sys.exit(42 if sys.version_info[:2] in ((3,11),(3,12),(3,13),(3,14)) else 1)"

if "%~1"=="" goto :try_py
"%~1" -c "%TEST%" >nul 2>&1
if "%errorlevel%"=="42" set PY="%~1"
if defined PY goto :found

:try_py
py -3 -c "%TEST%" >nul 2>&1
if "%errorlevel%"=="42" set "PY=py -3"
if defined PY goto :found

py -c "%TEST%" >nul 2>&1
if "%errorlevel%"=="42" set "PY=py"
if defined PY goto :found

python -c "%TEST%" >nul 2>&1
if "%errorlevel%"=="42" set "PY=python"
if defined PY goto :found

echo.
echo Could not find Python 3.11 to 3.14 on this PC.
echo Run this again with the full path to python.exe in quotes, for example:
echo   .\setup_env.cmd "C:\path\to\python.exe"
exit /b 1

:found
echo Using Python: %PY%

rem ---- 2. Create the environment --------------------------------------
if exist ".venv\Scripts\python.exe" goto :have_venv
echo Creating the .venv environment...
%PY% -m venv .venv
if errorlevel 1 goto :fail

:have_venv
rem ---- 3. Install packages --------------------------------------------
echo Updating pip...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :fail

echo.
echo Installing PyTorch, GPU build for CUDA 13.2. The download is a few GB.
rem --index-url       : PyTorch's own package index, which has the GPU builds.
rem --extra-index-url : the standard index, for the small supporting packages.
rem --log             : saves pip's detailed messages in case something fails.
".venv\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132 --extra-index-url https://pypi.org/simple --log logs\pip-install.log
if errorlevel 1 goto :fail

echo.
echo Installing the other packages listed in requirements.txt...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :fail

echo.
echo Registering this project's own code, the uavcount package...
".venv\Scripts\python.exe" -m pip install -e .
if errorlevel 1 goto :fail

rem Record the exact version of every installed package, so the same
rem environment can be rebuilt later or on another PC.
".venv\Scripts\python.exe" -m pip freeze --exclude-editable > requirements-lock.txt
if errorlevel 1 goto :fail

rem ---- 4. Check -------------------------------------------------------
echo.
echo Checking that PyTorch can use the GPU...
".venv\Scripts\python.exe" scripts\check_env.py
if errorlevel 1 goto :fail

echo.
echo Setup finished. The report is saved in logs\env_check.txt
exit /b 0

:fail
echo.
echo Setup stopped because the step above reported an error.
echo The messages above, and the files in the logs folder, say why.
exit /b 1
