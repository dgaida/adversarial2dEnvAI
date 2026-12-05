# Troubleshooting

Here you will find solutions to common problems.

## Installation fails while building pygame
Messages like `Unable to run "sdl-config"` or `Failed to build pygame` mean that there is no pre-built pygame package for your Python version, so pip tries to compile pygame itself. This currently happens with **Python 3.14**. With the current version of this package, pip stops earlier with the message `requires a different Python` instead.

Solution: install **Python 3.12** (or 3.10 to 3.13), create a new virtual environment with it and install the package again:

```bash
python3.12 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
```

With Anaconda, `conda env create -f environment.yml` creates an environment with Python 3.12 automatically.

## Pygame window does not open
Make sure that `render=True` is set in the `AgentInterface` and Pygame has been installed correctly.
