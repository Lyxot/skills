#!/usr/bin/env bash
# Prepare a Grok Build cloud machine (Ubuntu or macOS) for Unsloth work. Safe to rerun.
# The checkout's own installer builds the venv; this only adds the editable unsloth-zoo and dev tools.
# Usage: setup.sh [<repo>=<ref> ...]    refs as in checkout.sh; default: upstream's default branches
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
export REPOS="${REPOS:-/agent/repos}"
VENV_PY="${UNSLOTH_STUDIO_HOME:-$HOME/.unsloth/studio}/unsloth_studio/bin/python"
export PATH="$HOME/.local/bin:$PATH"

step() { printf '\n==> [%ss] %s\n' "$SECONDS" "$*"; }

step "Check out"
bash "$HERE/checkout.sh" "$@"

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
"$VENV_PY" "$HERE/check.py"
step "Done: $VENV_PY"
