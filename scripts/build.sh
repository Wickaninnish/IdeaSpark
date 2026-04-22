#!/bin/bash
# IdeaSpark GUI Build Script for Linux/macOS
# This script builds the IdeaSpark GUI application into a standalone executable

echo "========================================"
echo "IdeaSpark GUI Build Script"
echo "========================================"
echo

# Check if we're in the right directory
if [ ! -f "ideaspark.spec" ]; then
    echo "Error: ideaspark.spec not found. Please run this script from the project root."
    exit 1
fi

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "Error: Python3 is not installed"
    exit 1
fi

# Check PyInstaller
if ! python3 -c "import PyInstaller" &> /dev/null; then
    echo "PyInstaller not found. Installing..."
    pip3 install pyinstaller>=6.0
fi

# Install dependencies
echo
echo "Installing dependencies..."
pip3 install -r requirements.txt

# Clean previous builds
echo
echo "Cleaning previous builds..."
rm -rf build dist

# Run PyInstaller
echo
echo "Building IdeaSpark GUI..."
pyinstaller --clean --noconfirm ideaspark.spec

if [ $? -ne 0 ]; then
    echo
    echo "Build failed!"
    exit 1
fi

# Copy additional files to dist
echo
echo "Copying additional files..."
mkdir -p dist/IdeaSpark/data
[ -f "data/painpoint_dict.json" ] && cp "data/painpoint_dict.json" "dist/IdeaSpark/data/"
[ -f ".env.example" ] && cp ".env.example" "dist/IdeaSpark/.env.example"

# Create a README for the distribution
cat > "dist/IdeaSpark/README.txt" << EOF
IdeaSpark - AI-assisted Research Ideation System
==================================================

Quick Start:
1. Copy .env.example to .env
2. Edit .env and add your API keys
3. Run ./IdeaSpark

Data Storage:
- All data is stored in the 'data' folder next to the executable
- Experiment outputs are saved in the 'experiments' folder

For more information, visit the project repository.
EOF

echo
echo "========================================"
echo "Build completed successfully!"
echo "Output: dist/IdeaSpark/IdeaSpark"
echo "========================================"
