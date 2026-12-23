#!/usr/bin/env bash
# Point the repos on a Grok Build cloud machine at upstream code. Runs on Ubuntu, macOS and Git Bash.
# Usage: checkout.sh [<repo>=<ref> ...]    repos not named go to upstream's default branch
#   <ref>: a branch, tag or full commit SHA on upstream, pr/<number>, or fork:<branch>
# Example: checkout.sh unsloth=pr/1234 unsloth-zoo=fork:my-branch
# REPOS overrides the folder that holds the checkouts. Edits inside submodules are discarded.
set -euo pipefail

case "$(uname -s)" in
    MINGW* | MSYS*) REPOS="${REPOS:-/c/agent/repos}" ;;
    *) REPOS="${REPOS:-/agent/repos}" ;;
esac

upstream_of() {
    case "$1" in
        unsloth | unsloth-zoo | llama.cpp) echo "https://github.com/unslothai/$1.git" ;;
        stable-diffusion.cpp) echo "https://github.com/leejet/$1.git" ;;
        *) echo "unknown repo: $1" >&2; return 1 ;;
    esac
}

for pair in "$@"; do
    case "$pair" in
        ?*=?*) upstream_of "${pair%%=*}" >/dev/null ;;
        *) echo "expected <repo>=<ref>, got: $pair" >&2; exit 2 ;;
    esac
done

for repo in unsloth unsloth-zoo llama.cpp stable-diffusion.cpp; do
    dir="$REPOS/$repo"
    ref=""
    for pair in "$@"; do
        [ "${pair%%=*}" = "$repo" ] && ref="${pair#*=}"
    done

    if [ -n "$(git -C "$dir" status --porcelain --untracked-files=no --ignore-submodules)" ]; then
        echo "$dir has local changes; commit or discard them first" >&2
        exit 1
    fi
    # Upstream is fetched by URL, never saved as a remote: Grok Build ends an agent with "Access to
    # unslothai/... was denied" when a checkout has a remote its GitHub connection does not cover.
    git -C "$dir" remote remove upstream 2>/dev/null || true
    upstream="$(upstream_of "$repo")"

    if [ -z "$ref" ]; then
        branch="$(git -C "$dir" ls-remote --symref "$upstream" HEAD | sed -n 's|^ref: refs/heads/\([^[:space:]]*\).*|\1|p')"
        git -C "$dir" fetch -q "$upstream" "$branch"
    else
        # Not the default branch's name: a verified ref must not pass for main.
        branch="verify"
        case "$ref" in
            pr/*) git -C "$dir" fetch -q "$upstream" "pull/${ref#pr/}/head" ;;
            fork:*) git -C "$dir" fetch -q origin "${ref#fork:}" ;;
            *) git -C "$dir" fetch -q "$upstream" "$ref" ;;
        esac
    fi
    git -C "$dir" checkout -q --no-track -B "$branch" FETCH_HEAD
    if [ -f "$dir/.gitmodules" ]; then
        git -C "$dir" submodule sync -q --recursive
        git -C "$dir" submodule update -q --init --recursive --force --depth 1
    fi
    echo "$repo: ${ref:-upstream $branch} at $(git -C "$dir" log -1 --format='%h %cs %s')"
done
