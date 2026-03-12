@echo off
REM FARS GUI Build Script for Windows
REM This script builds the FARS GUI application into a standalone executable

echo ========================================
echo FARS GUI Build Script
echo ========================================
echo.

REM Check if we're in the right directory
if not exist "fars.spec" (
    echo Error: fars.spec not found. Please run this script from the project root.
    exit /b 1
)

REM Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python is not installed or not in PATH
    exit /b 1
)

REM Check PyInstaller
python -c "import PyInstaller" >nul 2>&1
if errorlevel 1 (
    echo PyInstaller not found. Installing...
    pip install pyinstaller>=6.0
)

REM Install dependencies
echo.
echo Installing dependencies...
pip install -r requirements.txt

REM Clean previous builds
echo.
echo Cleaning previous builds...
if exist "build" rmdir /s /q build
if exist "dist" rmdir /s /q dist

REM Run PyInstaller
echo.
echo Building FARS GUI...
pyinstaller --clean --noconfirm fars.spec

if errorlevel 1 (
    echo.
    echo Build failed!
    exit /b 1
)

REM Copy additional files to dist
echo.
echo Copying additional files...
if not exist "dist\FARS\data" mkdir "dist\FARS\data"
if exist "data\painpoint_dict.json" copy "data\painpoint_dict.json" "dist\FARS\data\"
if exist ".env.example" copy ".env.example" "dist\FARS\.env.example"

REM Create a README for the distribution
echo Creating distribution README...
(
echo FARS - Framework for Automated Research in Sensing
echo ==================================================
echo.
echo Quick Start:
echo 1. Copy .env.example to .env
echo 2. Edit .env and add your API keys
echo 3. Run FARS.exe
echo.
echo Data Storage:
echo - All data is stored in the 'data' folder next to the executable
echo - Experiment outputs are saved in the 'experiments' folder
echo.
echo For more information, visit the project repository.
) > "dist\FARS\README.txt"

echo.
echo ========================================
echo Build completed successfully!
echo Output: dist\FARS\FARS.exe
echo ========================================
