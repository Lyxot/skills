#!/usr/bin/env bash
# Prepare a Grok Build cloud machine (Ubuntu or macOS) for Unsloth work. Safe to rerun.
# The checkout's own installer builds the venv; this only adds the fork overlay and dev tools.
# Usage: setup.sh [repos-dir]    (default: /agent/repos)
set -euo pipefail

REPOS="${1:-/agent/repos}"
VENV_PY="${UNSLOTH_STUDIO_HOME:-$HOME/.unsloth/studio}/unsloth_studio/bin/python"
export PATH="$HOME/.local/bin:$PATH"

step() { printf '\n==> [%ss] %s\n' "$SECONDS" "$*"; }

step "Native build tools"
if [ "$(uname -s)" = Darwin ]; then
    for tool in cmake ninja; do
        command -v "$tool" >/dev/null || brew install "$tool"
    done
else
    sudo apt-get update
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y \
        build-essential cmake ninja-build curl git bubblewrap
    # The image points these at Clang, which cannot find libstdc++ there.
    sudo update-alternatives --set cc /usr/bin/gcc
    sudo update-alternatives --set c++ /usr/bin/g++
fi

step "Submodules"
for repo in "$REPOS"/*/; do
    if [ -f "$repo/.gitmodules" ]; then
        git -C "$repo" submodule update --init --recursive --depth 1
    fi
done

step "Unsloth installer (--local)"
(cd "$REPOS/unsloth" && UNSLOTH_SKIP_AUTOSTART=1 sh ./install.sh --local </dev/null)

step "Editable unsloth-zoo and dev dependencies"
uv pip install --python "$VENV_PY" --no-deps -e "$REPOS/unsloth-zoo"
# pytest 9.2.0 breaks later torch config reads after a monkeypatch undo.
uv pip install --python "$VENV_PY" \
    'pytest<9.2' pytest-asyncio pytest-xdist pytest-timeout httpx ruff modelscope playwright

step "Playwright Chromium"
if [ "$(uname -s)" = Darwin ]; then
    "$VENV_PY" -m playwright install chromium
else
    "$VENV_PY" -m playwright install --with-deps chromium
fi

step "Check"
# Not from $REPOS: there `import unsloth` finds the checkout folder, not the package.
cd "$HOME"
"$VENV_PY" - <<'EOF'
import importlib.metadata as md, platform, sys
import torch, unsloth, unsloth_zoo  # unsloth_zoo refuses to load before unsloth
print("python", platform.python_version(), sys.executable)
print("unsloth-zoo from", unsloth_zoo.__file__)
for name in ("unsloth", "unsloth-zoo", "torch", "transformers", "mlx", "mlx-vlm", "pytest", "playwright"):
    try:
        print(name, md.version(name))
    except md.PackageNotFoundError:
        print(name, "not installed")
print("cuda", torch.cuda.is_available(), "mps", torch.backends.mps.is_available())
EOF
step "Done: $VENV_PY"
