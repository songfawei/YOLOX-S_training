@echo off
REM ============================================================================
REM  train.bat - read dataset -> split 8:2 -> generate config -> train
REM
REM  Dataset layout (fixed, no other layout accepted):
REM      <dataset>\img\*.jpg      images
REM      <dataset>\label\*.xml    same-name VOC annotations (.txt for YOLO)
REM      <dataset>\classes.txt    one class per line, line order == class id
REM
REM  Usage:
REM      train.bat                      dataset defaults to TEST
REM      train.bat TEST
REM      train.bat D:\data\TEST
REM      train.bat TEST --max-iters 20   extra args are passed to scripts\train.py
REM ============================================================================
setlocal enabledelayedexpansion
chcp 65001 >nul
cd /d "%~dp0"

set "DATASET=%~1"
if "%DATASET%"=="" set "DATASET=TEST"
if "%DATASET%"=="-h" goto :usage
if "%DATASET%"=="--help" goto :usage
REM first arg starts with '-' -> it is a train.py flag, keep it and use the default dataset
if "%DATASET:~0,1%"=="-" (
    set "DATASET=TEST"
    set "SKIP_SHIFT=1"
)

for %%I in ("%DATASET%") do set "DSNAME=%%~nxI"
if "%DSNAME%"=="" set "DSNAME=TEST"
set "CONFIG=configs\%DSNAME%.yaml"

REM ---- locate a python that can import torch (project venv first)
set "PY="
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import torch" >nul 2>nul
    if not errorlevel 1 set "PY=.venv\Scripts\python.exe"
)
if not defined PY (
    where py >nul 2>nul
    if not errorlevel 1 (
        py -3.10 -c "import torch" >nul 2>nul
        if not errorlevel 1 set "PY=py -3.10"
    )
)
if not defined PY (
    python -c "import torch" >nul 2>nul
    if not errorlevel 1 set "PY=python"
)
if not defined PY (
    echo [ERROR] No Python with torch found.
    echo         Try: py -3.10 -m pip install -r requirements.txt
    exit /b 1
)

REM ---- collect extra args for train.py (everything after the dataset)
set "EXTRA="
if defined SKIP_SHIFT goto :collect
shift
:collect
if "%~1"=="" goto :run
set "EXTRA=!EXTRA! %~1"
shift
goto :collect

:run
echo ============================================================
echo  dataset : %DATASET%
echo  config  : %CONFIG%
echo  python  : %PY%
echo ============================================================
echo.
echo [1/2] Scanning dataset and splitting (val ratio 0.2) ...
%PY% scripts\split_dataset.py --dataset "%DATASET%" --val-ratio 0.2 --config "%CONFIG%"
if errorlevel 1 goto :fail

echo.
echo [2/2] Training with %CONFIG%
echo.
%PY% scripts\train.py -f "%CONFIG%" !EXTRA!
if errorlevel 1 goto :fail

echo.
echo [DONE] Output  : workdirs\%DSNAME%\
echo        Weights : last_ckpt.pth  (best_ckpt.pth appears after the first eval)
echo        Report  : the html file inside that folder
exit /b 0

:fail
echo.
echo [ERROR] Step failed, see messages above.
exit /b 1

:usage
echo Usage:
echo   train.bat                        dataset defaults to TEST
echo   train.bat TEST
echo   train.bat D:\data\TEST
echo   train.bat TEST --max-iters 20     extra args go to scripts\train.py
echo.
echo Dataset layout:
echo   ^<dataset^>\img\*.jpg   ^<dataset^>\label\*.xml   ^<dataset^>\classes.txt
exit /b 0
