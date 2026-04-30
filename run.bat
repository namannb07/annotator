@echo off
REM Manual Annotation Tool - Windows Launcher

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python is not installed or not in PATH.
    echo Please install Python 3.10 or later and add it to PATH.
    pause
    exit /b 1
)

REM Check if requirements are installed
python -c "import PIL" >nul 2>&1
if errorlevel 1 (
    echo Installing required packages...
    pip install -r requirements.txt
    if errorlevel 1 (
        echo Error: Failed to install requirements.
        pause
        exit /b 1
    )
)

REM Launch the annotation tool
python manual_annotate_gui.py
if errorlevel 1 (
    echo Error: Failed to launch annotation tool.
    pause
    exit /b 1
)
