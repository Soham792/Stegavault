@echo off
REM StegaVault Windows Setup Script
REM Run this once to set up your development environment.
REM Requirements: Python 3.11+, pip

echo.
echo ============================================
echo   StegaVault - Windows Setup
echo ============================================
echo.

REM Check Python version
python --version 2>NUL
if errorlevel 1 (
    echo ERROR: Python not found. Install Python 3.11+ from https://python.org
    pause
    exit /b 1
)

REM Create virtual environment
echo [1/5] Creating virtual environment...
python -m venv .venv
if errorlevel 1 ( echo ERROR: venv creation failed. & pause & exit /b 1 )

REM Activate venv
echo [2/5] Activating virtual environment...
call .venv\Scripts\activate.bat

REM Upgrade pip
echo [3/5] Upgrading pip...
python -m pip install --upgrade pip

REM Install core dependencies
echo [4/5] Installing StegaVault and dependencies...
pip install -e ".[dev]"
if errorlevel 1 (
    echo.
    echo NOTE: Some packages may have failed. Trying minimal install...
    pip install numpy scipy Pillow PyWavelets opencv-python-headless
    pip install pycryptodome argon2-cffi
    pip install click rich textual httpx reportlab jinja2
    pip install pytest pytest-cov hypothesis
    pip install -e . --no-deps
)

REM Check Rust for hot-path extensions
echo.
echo [5/6] Checking for Rust compiler (for high-performance extensions)...
pip install maturin
where cargo >NUL 2>NUL
if errorlevel 1 (
    echo.
    echo [OPTIONAL] Rust compiler not found.
    echo   To enable 10x-100x performance boosts, install Rust from: https://rustup.rs/
    echo   After installing, rerun this setup script or manually run:
    echo     cd stegavault_rust ^& maturin develop --release
    echo.
) else (
    echo Rust found! Building high-performance extensions...
    cd stegavault_rust
    maturin develop --release
    cd ..
)

REM Check Ollama
echo [6/6] Checking Ollama (optional, for local AI)...
where ollama >NUL 2>NUL
if errorlevel 1 (
    echo.
    echo [OPTIONAL] Ollama not found.
    echo   For local AI (free, offline), install from: https://ollama.com
    echo   Then run:  ollama pull deepseek-r1:7b
    echo   This fits in your 6-8GB VRAM and gives the best analysis quality.
    echo.
) else (
    echo Ollama found!
    echo Pulling recommended model for your hardware (6-8GB VRAM)...
    ollama pull deepseek-r1:7b
)

echo.
echo ============================================
echo   Setup complete!
echo ============================================
echo.
echo Quick start:
echo   .venv\Scripts\activate
echo   stegavault --help
echo   stegavault methods
echo   stegavault ai-check
echo.
echo Run tests:
echo   pytest tests\ -v
echo   pytest tests\ -v -m "not slow"
echo.
pause
