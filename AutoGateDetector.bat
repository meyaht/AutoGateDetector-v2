@echo off
REM AutoGateDetector launcher
REM Usage: drag a .npy file onto this bat file, or run:
REM   AutoGateDetector.bat C:\path\to\cloud.npy [--step 0.1] [--thickness 0.1]
REM
REM Pipeline: Z-pass (structural tier detection) -> X/Y gate detection -> GateDetector

set PYTHON=C:\Users\zkrep\AppData\Local\Programs\Python\Python312\python.exe
set SCRIPT=%~dp0pipeline.py

if "%~1"=="" (
    echo Usage: AutoGateDetector.bat ^<cloud.npy^>
    echo.
    echo Drop a .npy file onto this bat file to use defaults:
    echo   Z-pass: step=10cm, thickness=10cm
    echo   Then X/Y gate detection using detected structural tiers
    pause
    exit /b 1
)

echo Running AutoGateDetector on: %~1
echo.
"%PYTHON%" "%SCRIPT%" %1 %2 %3 %4 %5 %6
pause
