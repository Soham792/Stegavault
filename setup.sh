#!/bin/bash
set -e

echo ""
echo "============================================"
echo "  StegaVault - Linux/macOS Setup"
echo "============================================"
echo ""

# Check Python version
if ! command -v python3 &> /dev/null; then
    echo "ERROR: python3 not found. Please install Python 3.11+ from https://python.org"
    exit 1
fi

echo "[1/6] Creating virtual environment..."
python3 -m venv .venv

echo "[2/6] Activating virtual environment..."
source .venv/bin/activate

echo "[3/6] Upgrading pip..."
python3 -m pip install --upgrade pip

echo "[4/6] Installing StegaVault and dependencies..."
pip install -e ".[dev]"
pip install maturin

echo "[5/6] Checking for Rust compiler (for high-performance extensions)..."
if ! command -v cargo &> /dev/null; then
    echo "Rust compiler not found. Installing Rust..."
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
    source "$HOME/.cargo/env"
else
    echo "Rust compiler found!"
fi

echo "Building high-performance Rust bindings..."
cd stegavault_rust
maturin develop --release
cd ..

echo "[6/6] Checking Ollama (optional, for local AI)..."
if ! command -v ollama &> /dev/null; then
    echo ""
    echo "[OPTIONAL] Ollama not found."
    echo "  For local AI (free, offline), install from: https://ollama.com"
    echo "  Then run:  ollama pull deepseek-r1:7b"
    echo "  This fits in your 6-8GB VRAM and gives the best analysis quality."
    echo ""
else
    echo "Ollama found!"
    echo "Pulling recommended model for your hardware (6-8GB VRAM)..."
    ollama pull deepseek-r1:7b
fi

echo ""
echo "============================================"
echo "  Setup complete!"
echo "============================================"
echo ""
echo "Quick start:"
echo "  source .venv/bin/activate"
echo "  stegavault --help"
echo "  stegavault methods"
echo "  stegavault ai-check"
echo ""
echo "Run tests:"
echo "  pytest tests/ -v"
echo "  pytest tests/ -v -m \"not slow\""
echo ""
