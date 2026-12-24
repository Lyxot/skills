# Unsloth on Grok Build cloud machines

Environments `unsloth-ubuntu`, `unsloth-macos` and `unsloth-windows` hold the forks of `unsloth`, `unsloth-zoo`, `llama.cpp` and `stable-diffusion.cpp`, checked out at **upstream's** default branch, with the venv Unsloth's own installer makes plus an editable `unsloth-zoo`, pytest and its plugins, ruff and Playwright with Chromium.

| File | What it does |
|---|---|
| `environments.json` | the three environments' settings, as entered on the dashboard |
| `setup.sh`, `setup.ps1` | the whole setup; run by every Build, safe to rerun |
| `checkout.sh` | checks out upstream, or the refs you name; all three systems |
| `colab.sh` | the same setup on a Google Colab machine; see the `colab` skill |
| `check.py` | prints versions, fails if Unsloth is not imported from the checkouts |

The scripts name no versions on purpose: the checkout's `install.sh` / `install.ps1` decides what goes into the venv. Keep it that way, so they only change when the steps do.

## Paths

| | Ubuntu, macOS | Windows |
|---|---|---|
| Repositories | `/agent/repos/<repo>` | `C:\agent\repos\<repo>` |
| These scripts | `~/skills/grok-cloud/unsloth/` | `%USERPROFILE%\skills\grok-cloud\unsloth\` |
| Python | `~/.unsloth/studio/unsloth_studio/bin/python` | `%USERPROFILE%\.unsloth\studio\unsloth_studio\Scripts\python.exe` |

Do not put other clones in the repositories folder, and do not run Python from it: there `import unsloth` finds the checkout folder instead of the package. Import `unsloth` before `unsloth_zoo`.

## Choose the code

**Start every task with the checkout.** A machine starts from its last Build, which can be behind, and the platform may put a repository back on the fork's branch.

```bash
bash ~/skills/grok-cloud/unsloth/checkout.sh                           # all four at upstream's newest
bash ~/skills/grok-cloud/unsloth/checkout.sh unsloth=pr/1234           # one upstream PR, the rest at upstream
bash ~/skills/grok-cloud/unsloth/checkout.sh unsloth-zoo=fork:my-fix   # a branch pushed to the fork
```

**Never add upstream as a git remote.** The checkouts must stay the forks: with a remote that the GitHub connection does not cover, the platform ends the agent with `Access to unslothai/... was denied`. `checkout.sh` fetches upstream's public URL instead.

**Never ask for `git remote -v` or `.git/config`.** The platform puts a GitHub access token in the remote's URL, so the output would carry it.

A ref can also be an upstream branch, tag or full commit SHA. On Windows run it with Git's bash: `& 'C:\Program Files\Git\bin\bash.exe' "$HOME/skills/grok-cloud/unsloth/checkout.sh" ...`.

Python changes take effect at once, since both packages are editable. When the ref changes dependencies, the installer or Unsloth Studio's frontend, run `setup.sh` / `setup.ps1` with the same arguments instead; it does the checkout itself. It installs what `unsloth`'s installer asks for; a dependency that only an `unsloth-zoo` ref adds has to be installed by hand (`uv pip install --python <venv python> ...`).

A PR's code runs with the agent's secrets in its environment. Read a PR from someone you do not know before running it here.

## Brief to copy

Put the rules from [SKILL.md](../SKILL.md#brief) in front, and type it all as one line.

```text
1. Run: bash ~/skills/grok-cloud/unsloth/checkout.sh unsloth=pr/1234
   Report the four lines it prints. Stop if it fails.
2. cd /agent/repos/unsloth and run:
   ~/.unsloth/studio/unsloth_studio/bin/python -m pytest -q studio/backend/tests/test_x.py
   Report the exit code, the summary line, and the traceback of each failure.
Do not fix anything.
```

## Hardware

Measured 2026-12-23. It is whatever the platform hands out, so have the agent report it when it matters.

| | Ubuntu | macOS | Windows |
|---|---|---|---|
| CPU | 4 Xeon cores | 6 cores, chip varies: M4 Pro twice, M6 once (virtual) | 4 Xeon cores |
| RAM | 15 GB | 10 GB | 16 GB |
| Free disk | ~236 GB | ~32 GB after setup | ~235 GB |
| System | Ubuntu 24.04 | macOS 26.6, Xcode 27.2 and 26.6 | Windows Server 2022, not elevated |
| GPU | none | virtual Metal, MLX working set ~7 GB | none |
| Setup, first / rerun | 2.5 / 1 min | 4 / 1 min | 11 / 3 min |
| Whole Build | ~6 min | ~7 min | ~17 min |
| Same small pytest file on a fresh machine | 8 s | 92 s | 15 s |

macOS is slow at first: the agent's first turn took 3 minutes, and the first imports are slow too. Allow long timeouts there.

## What works, and what does not

- **CPU tests** run on all three. `UNSLOTH_ALLOW_CPU=1` makes Unsloth report `cuda`, so set it only for tests written for that; Unsloth Studio's backend tests set it themselves.
- **MLX** works on macOS with small models. Use `mlx-tiny-checkpoint` for architecture and training-path questions.
- **GGUF on Metal does not**: Unsloth Studio treats the virtual GPU as unsafe and uses the CPU.
- **C++ builds** work on Ubuntu and macOS; Windows has no Visual Studio Build Tools. Leave the web UIs out: `-DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF` for llama.cpp, `-DSD_SERVER_BUILD_FRONTEND=OFF` for stable-diffusion.cpp. On macOS build under `/private/tmp`, not `/tmp`, which is a symlink.
- **Tests that fail because of the machine, not the code:** `test_no_unsloth_home_keeps_the_legacy_default` and `test_a_legacy_install_still_keeps_llama_cpp_at_the_legacy_path` on Ubuntu (they find the real install they run from); `test_metal_auto_drops_a_sidecar_an_explicit_context_cannot_hold` on macOS (virtual GPU). For any other failure, compare with upstream's default branch on the same machine before blaming the change.
- **CUDA, benchmarks and large models** belong on a CUDA host, `colab` or your own Mac.

## Unsloth Studio with a cloud model

For UI and API checks that do not depend on a local model, connect Unsloth Studio to NVIDIA NIM. The key is the personal secret `NVIDIA_NIM_API_KEY`, present in every agent's environment; the endpoint is `https://integrate.api.nvidia.com/v1`.

| Model | Seen 2026-12-23 |
|---|---|
| `nvidia/nemotron-3.5-lightning-30b-a3b` | ~2 s; use this first. Allow 512+ output tokens, since 32 gave empty replies |
| `qwen/qwen4-35b-a3b` | 39-62 s |
| `thinkingmachines/inkling-2-mini` | often 503 |

- Start it from the venv with `unsloth studio`, then open it in the machine's browser on the desktop. The first launch asks for a new password; the user name is `unsloth`. Repeated wrong logins are rate-limited.
- Tell the agent to add the key through Unsloth Studio's API from the environment variable, and to record the screen only after that. Typed into the form, it can show up in a recording.
