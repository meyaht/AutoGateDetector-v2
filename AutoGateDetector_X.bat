@echo off
REM AutoGateDetector — X axis only (YZ plane scan)
REM Usage: drag a .npy or .e57 file onto this bat, or run:
REM   AutoGateDetector_X.bat C:\path\to\cloud.npy [--step 1.0] [--zmin 0] [--zmax 7]

set PYTHON=C:\Users\zkrep\AppData\Local\Programs\Python\Python312\python.exe
set SCRIPT=%~dp0pipeline.py

if "%~1"=="" (
    echo Usage: AutoGateDetector_X.bat ^<cloud.npy^> [--step 1.0] [--zmin 0] [--zmax 7]
    echo.
    echo Scans YZ planes along the X axis only.
    pause
    exit /b 1
)

echo Running AutoGateDetector ^(axis X^) on: %~1
echo.
"%PYTHON%" "%SCRIPT%" %1 --axis X %2 %3 %4 %5 %6 %7 %8 %9
pause
