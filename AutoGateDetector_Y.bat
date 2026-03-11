@echo off
REM AutoGateDetector — Y axis only (XZ plane scan)
REM Usage: drag a .npy or .e57 file onto this bat, or run:
REM   AutoGateDetector_Y.bat C:\path\to\cloud.npy [--step 1.0] [--zmin 0] [--zmax 7]

set PYTHON=C:\Users\zkrep\AppData\Local\Programs\Python\Python312\python.exe
set SCRIPT=%~dp0pipeline.py

if "%~1"=="" (
    echo Usage: AutoGateDetector_Y.bat ^<cloud.npy^> [--step 1.0] [--zmin 0] [--zmax 7]
    echo.
    echo Scans XZ planes along the Y axis only.
    pause
    exit /b 1
)

echo Running AutoGateDetector ^(axis Y^) on: %~1
echo.
"%PYTHON%" "%SCRIPT%" %1 --axis Y %2 %3 %4 %5 %6 %7 %8 %9
pause
