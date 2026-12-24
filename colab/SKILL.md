---
name: colab
description: Run GPU work on Google Colab through Google's `colab` CLI without leaking paid VMs or losing results. Use before renting a Colab GPU or CPU runtime, running a script or a long training/eval job on one, moving code or data to it, or when a Colab session is lost, stuck, orphaned or still billing. Covers picking a tier by cost and memory, detached long jobs and how to wait on them, file transfer, and cleanup.
---

# colab

Colab sessions are rented VMs billed in compute units (CU) by the hour until released. The CLI ships its own reference skill, `colab-operator` (commands, auth, `exec`/`run`/`ssh` details; also printed by `colab skill`); read it once. This skill covers what that reference leaves out, and where the two disagree this one was checked against the live CLI.

Facts below are marked **[here]** (measured on this account), **[reported]** (from other accounts' runs, not measured here) or **[untested]**.

## Before renting

```bash
uv tool list | grep google-colab-cli   # need >= 0.8.1; upgrade: uv tool upgrade google-colab-cli
colab usage                            # free; checks auth, shows CU balance and running assignments
colab sessions                         # free; lists live VMs, [?] = one this machine has no record of
```

`colab-operator` is linked into `~/.agents/skills` and `~/.claude/skills` straight from the CLI's install, so it updates with the CLI. An upgrade that changes the tool's Python version moves that folder: if `~/.agents/skills/colab-operator/SKILL.md` is missing, relink both with `ln -sfn "$(ls -d ~/.local/share/uv/tools/google-colab-cli/lib/python3*/site-packages/colab_cli)" <dir>/colab-operator`.

0.7.2 shipped a broken `jupyter-kernel-client` pin (every `exec` failed with `JupyterSubprotocol`); 0.8.1 pins 0.9.0 itself. 0.8.1 also refreshes the runtime token before its 1 h expiry, which 0.7.x did not [code read, 0.8.1; not yet seen live].

## Cost rules

- Always `colab new -s <name>`; every later command takes `-s <name>`.
- `--gpu` accepts only `T4 L4 G4 A100 H100`; anything else silently becomes an A100. `--high-mem` picks the high-RAM shape (on A100 that is the 80 GB card).
- End every session with `colab stop -s <name>`, then confirm `colab usage` shows `Active assignments: 0`. A forgotten VM can bill until Colab's 24 h cap [reported; 0.7.x, whose keep-alive daemon pinged it].
- Never run `colab new -s NAME` again over a live session of the same name: the old VM keeps billing with no local record. [reported]
- Do not run bare `colab ssh` or `colab ssh -s NAME` without `-- CMD`: with no matching session it creates a billable runtime.

| Tier | CU/h | VRAM GB | RAM GB | vCPU | bf16 | Source |
|---|---|---|---|---|---|---|
| CPU (default) | 0.08 | – | – | – | – | [here] ready in 5 s; use it to test recipes |
| T4 | 1.07 | 15 | 12.7 | 2 | no (sm75) | [here] ready in 16 s |
| T4 `--high-mem` | 1.27 | 15 | 51 | 8 | no | [reported] |
| L4 | 1.54 | 22.5 | 53 | 12 | yes, fp8 | [reported] |
| A100 | 5.3 | 40 | 83.5 | 12 | yes | [reported] |
| A100 `--high-mem` | 6.77 | 80 | 167 | – | yes | [reported] |
| G4 (RTX PRO 6000) | 8.9 | 95.6 | 177 | 48 | yes, fp8 | [reported] often slow or never ready |
| H100 | ? | 80 | ? | – | yes | [reported] unreliable; last resort |

Time to first exec, p90 [reported]: T4 175 s, L4 445 s, A100 474 s. Pick the cheapest tier whose VRAM and RAM fit; the T4's 12.7 GB of system RAM usually runs out before its GPU memory. The T4 has 2 vCPUs: JPEG decoding tops out near 190 img/s whatever `num_workers` is [here], so cache decoded tensors for training.

## Short work: `colab exec`

```bash
colab exec -s <name> -f script.py --timeout 600   # default --timeout is 30 s
```

On 0.8.1 the exit code is the script's [here]: an exception exits 1, `sys.exit(7)` exits 7. Older notes saying `exec` exits 0 on a raised cell describe 0.7.x. Shell lines are not checked: a `%%bash` cell or `!cmd` whose command fails still exits 0, so run shell steps with `subprocess.run(..., check=True)`.

Kernel state persists across `exec` calls in one session. Anything longer than a few minutes goes through `colab-job` below, not a long `exec`: a cell's websocket can drop, and nothing then reports the job's end.

## Long work: `colab-job`

Detaching on the VM is required: the job must outlive the CLI call and the kernel. Detaching on the local side is not: the local wait is an ordinary background command whose exit is the job's exit.

Write the full path on every call; shell variables do not carry between Bash calls.

```bash
~/.agents/skills/colab/scripts/colab-job launch -s <name> --id train1 -- python -u train.py --seed 0
# then, as a background Bash call teed to a log (mkdir -p logs first):
{ ~/.agents/skills/colab/scripts/colab-job wait -s <name> --id train1 --every 60 2>&1; echo "=== EXIT $? ==="; } | tee logs/colab_train1_$(date +%Y%m%d_%H%M%S).log
~/.agents/skills/colab/scripts/colab-job tail -s <name> --id train1 -n 40   # progress on demand
```

`launch` starts the command through a bash wrapper in its own process group under `/content`, logging to `/content/jobs/<id>.log`, and records the wrapper's pid and start time. Each id is used once. `wait` checks every `--every` seconds whether the wrapper is still running, prints new log lines, and exits with:

| Code | Meaning | What to do |
|---|---|---|
| job's own code | the job finished; 137 means it was killed by SIGKILL, usually out of memory | read the log |
| 90 | the session could not be reached: stopped, reset, or 3 failed polls in a row | run `colab sessions` first. If the session is still listed, the Mac's network blinked: run `wait` again. Never go straight to `colab new` |
| 91 | the job vanished without an exit code: its whole process group was killed or the VM reset | check `colab sessions` and `/content` |
| 92 | still running after `--max-wait` (default 24 h) | run `wait` again or stop it |
| 93 | no such job, id already used, or the helper failed | read its output |

Codes 90 to 93 are reserved, so jobs should not exit with them. Each poll is a `colab exec` cell on the session's kernel, so a long `exec` in the same session holds the polls back and can end `wait` with 90; run other work in its own session, or rerun `wait` afterwards. Checked live on 0.8.1 [here]: a job's exit 3 passes through, killing only the job's Python process gives 137, killing its group gives 91, a stopped session gives 90, and the job keeps running through `colab restart-kernel` (the kernel pid changed, the job kept logging). Print progress with `flush=True` (or `python -u`), and write checkpoints and results to files: a VM reset wipes `/content`.

**[untested]**: a job running past 1 h on this account, and whether Colab counts a detached job as activity. 0.8.1 has no keep-alive daemon and leaves liveness to kernel activity, and a detached job leaves the kernel idle, so `wait`'s polls may be what keeps the VM alive; keep `--every` at a few minutes or less. On the free tier, under 0.7.2, one idle T4 was reset within about 2 h of its last command, wiping `/content` [here]. Copy results off as soon as a job ends.

## Unsloth tests, builds and UI checks on a CPU machine

A CPU machine (0.08 CU/h, 2 vCPUs, 12 GB RAM) runs a PR's tests, Linux builds, the installer and browser UI checks. Installing everything takes about 9 minutes, so keep one session for related checks and stop it after the last.

```bash
colab new -s pr1234
~/.agents/skills/colab/scripts/colab-job launch -s pr1234 --id setup -- bash -c 'git clone -q --depth 1 https://github.com/Lyxot/skills.git /content/skills && bash /content/skills/grok-cloud/unsloth/colab.sh unsloth=pr/1234'
~/.agents/skills/colab/scripts/colab-job launch -s pr1234 --id tests -- bash -c 'cd /content/repos/unsloth && env -u PYTHONPATH -u MPLBACKEND /content/studio/unsloth_studio/bin/python -m pytest -q -p no:cacheprovider studio/backend/tests/test_x.py'
```

- Wait for `setup` before launching `tests`. Refs are those of `grok-cloud/unsloth/checkout.sh`: `pr/<number>`, `fork:<branch>`, a branch, tag or SHA; repos you do not name go to upstream. For unpushed work, upload a diff and `git apply` it.
- Add `--gpu T4` only when the test needs CUDA: the same setup, 13 times the price.
- **UI checks:** start `studio/backend/run.py --host 127.0.0.1 --port 8899` with that Python, drive it with headless Playwright Chromium (installed by the setup), and `colab download` the screenshots. There is no desktop to watch; use `grok-cloud` for that, or for macOS and Windows.

## Moving code and data

- Downloads on the VM are fast (~200 MB/s from PyTorch's CDN) [here]; `colab upload` from this Mac ran at ~3.5 MB/s and `colab download` at ~7 MB/s [here]. Fetch datasets and weights on the VM (`wget`, `git clone`, Hugging Face), never push them from the Mac.
- Ship code as a `git clone` plus a diff, not a tarball. A cell over ~8 MB stops streaming output and stalls; 4 MB was fine [reported]. `exec -f` sends the file inside the cell, so the same limit applies.
- Results: `colab download -s <name> /content/... <local>` for small files; push large ones to Drive or the Hugging Face Hub from the VM.
- `colab drivemount` and `colab auth` need a person at the terminal; ask the user to run them.
- Colab's Python is not the local venv's (3.13 with torch 2.11 + cu128 preinstalled, Sept 2026 [here]). For pinned dependencies make a venv on the VM with `uv venv --seed` and unset `PYTHONPATH` first, or Colab's `/env/python` packages leak in [reported].

## Cleanup and recovery

- `colab sessions` shows `[?]` for a VM with no local record (a lost session, a browser tab, another `--config`). Release it with `colab stop -s <endpoint>` [here, 0.8.1: a VM made under another config showed as `[?]` and stopped by endpoint], or every one with `colab stop --all`. Ask before stopping a `[?]` VM you did not start: it may be the user's notebook.
- `Session ... appears to be lost (404/401)` on `exec` deletes the local record but can leave the VM assigned and billing [here, 0.7.2]. Run `colab sessions` right after and stop any `[?]` endpoint left behind.
- `RuntimeError: Connection was lost` right after `colab new` or `restart-kernel`: the kernel websocket opened slowly. Retry the same call; setting `REQUEST_TIMEOUT=90` in the environment is reported to avoid it.
- A capacity refusal (`too many sessions`, `resource exhausted`, `no accelerator quota`, HTTP 412/429) is not a bug in the job: wait a minute and retry, or take another tier.
