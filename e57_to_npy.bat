@echo off
REM e57_to_npy launcher
REM Usage: drag a .e57 file onto this bat, or run:
REM   e57_to_npy.bat C:\path\to\cloud.e57 [C:\path\to\output.npy]

set PYTHON=C:\Users\zkrep\AppData\Local\Programs\Python\Python312\python.exe
set SCRIPT=%~dp0e57_to_npy.py

if "%~1"=="" (
    echo Usage: e57_to_npy.bat ^<cloud.e57^> [output.npy]
    echo.
    echo Drop a .e57 file onto this bat to convert it.
    echo Output defaults to the same folder with .npy extension.
    pause
    exit /b 1
)

echo Converting: %~1
echo.
"%PYTHON%" "%SCRIPT%" %*
pause
