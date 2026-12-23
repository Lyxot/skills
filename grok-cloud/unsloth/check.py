"""Print what the venv holds; fail if Unsloth does not import from the checkouts."""

import importlib.metadata as md
import platform
import sys

import torch
import unsloth  # unsloth_zoo refuses to load before unsloth
import unsloth_zoo

print("python", platform.python_version(), sys.executable)
print("unsloth from", unsloth.__file__)
print("unsloth-zoo from", unsloth_zoo.__file__)
for name in ("unsloth", "unsloth-zoo", "torch", "transformers", "mlx", "mlx-vlm", "pytest", "playwright"):
    try:
        print(name, md.version(name))
    except md.PackageNotFoundError:
        print(name, "not installed")
print("cuda", torch.cuda.is_available(), "mps", torch.backends.mps.is_available())
if any("repos" not in m.__file__ for m in (unsloth, unsloth_zoo)):
    sys.exit("unsloth or unsloth-zoo is not the editable checkout")
