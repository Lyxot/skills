#!/usr/bin/env bash
# Prepare a Google Colab machine for Unsloth work: clone the repos, then run setup.sh. Safe to rerun.
# Usage: colab.sh [<repo>=<ref> ...]    refs as in checkout.sh
set -euo pipefail

export REPOS="${REPOS:-/content/repos}" UNSLOTH_STUDIO_HOME="${UNSLOTH_STUDIO_HOME:-/content/studio}"
unset PYTHONPATH MPLBACKEND # Colab's own, which would leak its packages into the venv

mkdir -p "$REPOS"
for repo in unsloth unsloth-zoo llama.cpp stable-diffusion.cpp; do
    # From the forks, so that fork:<branch> works; checkout.sh gets upstream by URL.
    [ -d "$REPOS/$repo/.git" ] || git clone -q --filter=blob:none "https://github.com/${FORK_OWNER:-Lyxot}/$repo.git" "$REPOS/$repo"
done
bash "$(dirname "$0")/setup.sh" "$@"
