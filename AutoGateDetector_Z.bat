@echo off
REM AutoGateDetector Z-pass launcher
REM Slices the XY plane along Z in 10cm steps — no gate detection, images only.
REM Usage: drag a .npy file onto this bat file.

set PYTHON=C:\Users\zkrep\AppData\Local\Programs\Python\Python312\python.exe
set SCRIPT=%~dp0pipeline.py

if "%~1"=="" (
    echo Usage: AutoGateDetector_Z.bat ^<cloud.npy^>
    echo.
    echo Drop a .npy file onto this bat file.
    echo Scans Z from zmin to zmax in 10cm slices, no detection.
    pause
    exit /b 1
)

echo Running AutoGateDetector Z-pass on: %~1
echo.
"%PYTHON%" "%SCRIPT%" %1 --axis Z --step 0.1 --thickness 0.1 --no-launch --no-gd %2 %3 %4 %5 %6
pause
