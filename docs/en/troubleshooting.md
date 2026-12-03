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

## Many TensorFlow messages at startup
On import, lines like `oneDNN custom operations are on`, `This TensorFlow binary is optimized to use available CPU instructions` or `Could not load dynamic library 'libcudart.so.12'` appear. These are notices, not errors: TensorFlow looks for a GPU, finds none and computes on the CPU. The CNN works anyway.

You can hide them with two environment variables that must be set **before** the first import:

```python
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # only show real errors
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"  # turn off oneDNN and its notice

from custom_grid_env.interface import AgentInterface
```

In a notebook this only works as long as TensorFlow has not been loaded yet. Otherwise restart the kernel and run this cell first.

## Startup takes a few seconds
`import custom_grid_env` loads TensorFlow for the CNN and therefore takes a few seconds. Each new `AgentInterface` also loads the CNN model. This is normal.

So create the `AgentInterface` once and start new episodes with `reset()` instead of creating a new interface for every episode.

## No pygame window (Colab, WSL, server)
A window only appears if `render=True` is set (the default) and the computer has a graphical desktop.

- **Google Colab, SSH or a server**: There is no screen, so pygame draws invisibly. You get the current image as a NumPy array with `frame = interface.env.render()` and show it with `plt.imshow(frame)`, as the notebooks do.  
- **WSL**: Windows only appear with WSLg, which is included in current WSL versions. If necessary, update WSL in Windows with `wsl --update`.  
- **Error `No available video device`** (older pygame versions): Set `os.environ["SDL_VIDEODRIVER"] = "dummy"` before creating the `AgentInterface`. Drawing then happens without a window and `interface.env.render()` still returns the image.  

## Task Planning: "LLMClient not initialized"
The messages `GROQ_API_KEY not found for groq provider` and `LLMClient not initialized` mean that no API key for the language model was found. How to create and store a key is described in the [Task Planning tutorial](tutorial/task_planning.md#setting-up-the-api-key).
