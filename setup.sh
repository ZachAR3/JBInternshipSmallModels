#!/bin/bash
# Exit immediately if a command exits with a non-zero status
set -e

echo "Setting up Word2Vec NumPy Environment..."

# Create a Python virtual environment named 'venv'
python3 -m venv venv

# Activate the virtual environment
source venv/bin/activate

# Upgrade pip to the latest version
pip install --upgrade pip

# Install the necessary dependencies from requirements.txt
pip install -r requirements.txt

echo "============================================================"
echo "Environment setup complete!"
echo "To activate the environment and run the script, use:"
echo "  source venv/bin/activate"
echo "  python word2vec_numpy.py"
echo "============================================================"
