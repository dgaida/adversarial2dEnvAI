# Installation

This section explains how to install the `custom_grid_env` library on your system.

## Prerequisites

You need **Python 3.10 to 3.13**; **Python 3.12** is recommended. Python 3.14 is not supported yet because `pygame` does not provide pre-built packages for it (see [Troubleshooting](troubleshooting.md)). It is recommended to use a virtual environment.

Check your Python version with:

```bash
python --version
```

## Installation from Source

1. Clone the repository:  
   ```bash
   git clone https://github.com/dgaida/adversarial2dEnvAI.git
   cd adversarial2dEnvAI
   ```

2. Install the package in editable mode:  
   ```bash
   pip install -e .
   ```

This will install all necessary dependencies such as `gymnasium`, `numpy`, `pygame`, `tensorflow`, `matplotlib`, and `scikit-learn`.

## Installation with Anaconda

If you use Anaconda or Miniconda, you can create the environment directly from the `environment.yml` file:

```bash
# Create and activate the environment
conda env create -f environment.yml
conda activate custom_grid_env

# Install the package in editable mode
pip install -e .
```

## Verification

You can verify the installation by trying to import the package in Python:

```python
import custom_grid_env
print(custom_grid_env.__version__)
```
