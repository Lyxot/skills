---
name: grok-cloud
description: Use Grok Build (formerly Cursor) cloud machines - Ubuntu, Windows and macOS VMs with a terminal and a desktop - to run tests, builds, installers and live UI checks away from this machine. Use when work needs an OS this machine is not, a clean install, a real desktop on Windows, macOS or Linux, or should not load this machine; and when creating, updating or debugging a saved cloud environment. Covers the `grokcloud` API client, picking and maintaining environments, briefing the agent that operates the machine, the browser terminal and desktop, and the limits. No GPU compute - use `colab` for CUDA.
---

# grok-cloud

What you want from Grok Build is the **machine**. Every machine comes with an agent, and that agent is only the hands: tell it exactly what to run and what to report, then judge the output yourself. Do not hand it the thinking.

A **saved environment** is a name for an OS, a set of repositories and an install script. A **Build** runs the install script once and snapshots the disk; agents start from the newest successful Build, so the setup is already done when they begin.

For Unsloth work read [unsloth/README.md](unsloth/README.md) too: its environments, paths, hardware, known failures and a brief to copy.

## Is it the right place?

| Need | Use |
|---|---|
| Tests, builds or an installer on Windows, macOS or Ubuntu | here |
| A real desktop: open the app, click through it, take screenshots | here |
| CUDA, large models | `colab`, or your own CUDA host |
| Benchmarks, or anything where timing matters | your own machines: these are shared VMs and the CPU model varies |
| A quick check this machine can do itself | this machine |

## Client

`scripts/grokcloud` (Python 3.9+, no dependencies) wraps the [Cloud Agents API](https://docs.grok.com/build/agents-window/cloud-agent/api/endpoints).

**The key is the user's to create and enter.** They create one at https://grok.com/dashboard/api-keys and run `grokcloud login` in their own terminal, which stores it in the macOS Keychain. Over SSH the Keychain is locked: run `security unlock-keychain` first. On other systems set `CURSOR_API_KEY`. Never ask for the key in chat, print it, or put it on a command line. If a command says there is no key, ask the user to log in.

```bash
G=~/.agents/skills/grok-cloud/scripts/grokcloud
$G env list                          # saved environments
$G run unsloth-ubuntu -f brief.md    # start an agent there; prints its ID and URL
$G wait bc-...                       # block until it ends, print its final message; exit 0 = finished
$G send bc-... "Now run ..."         # follow-up on the same machine; --steer while it is still running
$G artifacts bc-... -o out/          # download screenshots, recordings, logs
$G cancel bc-... ; $G archive bc-...
$G api GET agents/bc-.../usage       # any other endpoint
```

- `run` puts a short preamble before your prompt: work on this machine, no commits, pushes or PRs, no secrets in output, report raw output. Your brief only needs the task.
- Run `wait` as a background command, and let its exit wake you. **Exit 0 means the agent finished, not that the tests passed**: read the result.
- Reuse one agent for related steps: the machine keeps its files. Start separate agents for independent work or different systems.
- Give each `run` a `--name` the user will recognise in their list, and archive the agent when you are done with it.

### No credits

With no prepaid credits, `run` fails with `usage_limit_exceeded` for every model, even with plan allowance left. Buying credits is the user's decision. An agent started in the browser uses the allowance, and the API can drive it from there:

1. Open https://cursor.com/agents, pick the saved environment by name, and check with a screenshot that the picker shows it: it keeps the last one used, and text typed while it is closed becomes the prompt. Then send `Do not run anything yet. Reply with exactly: READY`.
2. Take the ID from the page's URL, or from `$G ls`.
3. `$G send --first bc-... -f brief.md`, then `wait` and `artifacts` as usual. `--first` adds the rules that `run` adds.

## Brief

The agent starts with no knowledge of your conversation. Say:

1. **Which code**: the exact repository and ref to check out, and to report the commit it got.
2. **Which commands**, in order, verbatim. It is a new shell on a machine you have not seen, so use absolute paths.
3. **What to do on failure**: normally "report the output and go on; do not fix anything".
4. **What to report**: exit codes, the summary line, failing test names with tracebacks, versions.
5. **For UI work**: which screens, what to click, what to capture as an artifact.

Treat its report as a claim. For anything that matters ask for the raw output, or open the terminal and look.

## Browser

Use it for what the API cannot do: `https://cursor.com/agents/<id>` has **Terminal** and **Desktop** in the right panel, on the same machine the agent uses. Good for UI checks, watching an app live, or poking at a failure by hand. With browser tools:

- To start a chat there, pick the saved environment by name in the project picker. That also fixes the OS. Picking bare repositories instead starts an unprepared Ubuntu machine.
- Enter sends the message, so type a brief as one line.
- Pages go stale: reload before concluding that nothing happened.

## Create and maintain an environment

Keep the setup script in a repository and make the environment's `install` a one-liner that fetches and runs it. Then changing the setup means pushing the script and starting a Build, never editing the environment.

Definitions live in a JSON file such as [unsloth/environments.json](unsloth/environments.json): `name`, `repos`, and `environment`, which is an [environment.json](https://docs.grok.com/build/agents-window/cloud-agent/configuration-in-code).

```bash
$G env apply unsloth/environments.json   # create what is missing, update what differs
$G env build NAME                        # after changing the setup script
$G env wait NAME                         # block until the newest Build ends (run in the background)
$G env builds NAME                       # status of the last Builds
$G env log NAME [BUILD]                  # why one failed
```

Without a key, use the [dashboard](https://grok.com/dashboard/cloud-agents) → **Environments** → **New environment** → repositories, name, platform → **Skip & save**, then turn on **Install script** in its page. **Trigger build** defaults to a draft, which agents do not start from; turn that off.

- Test a changed script on a running agent first (`bash setup.sh`), then push and Build. An agent keeps its old Build when the newest one fails, so a broken script shows up as stale code, not as an error.
- An install script must be safe to rerun, must not wait for input, and must fail loudly: check `$LASTEXITCODE` in PowerShell.
- Personal secrets reach agents, not Builds, and only agents started after the secret was added. The user adds them under [Secrets](https://grok.com/dashboard/cloud-agents/secrets/personal).
- An agent that ends in `ERROR` without a message: open its page, which shows the reason; the API does not return it.
- Deleting an environment or agent cannot be undone, so the client has no command for it. Ask the user.

## Limits

- No GPU compute on any system. macOS has a virtual GPU: Metal works with little memory.
- Windows and macOS are in beta. macOS can be out of capacity (`No capacity is available`): retry later. No Docker on macOS.
- Processes stop when an agent goes idle and its machine sleeps; files stay. Start servers again after a pause.
- A machine is not permanent (macOS: 7 days at most). Copy out what you need as artifacts.
- Grok and Composer models use the plan's weekly allowance, [third-party models](https://docs.grok.com/build/agents-window/models-and-pricing) prepaid credits. Tokens used: `api GET agents/ID/usage`.

## Docs

[Overview](https://docs.grok.com/build/agents-window/cloud-agent) · [setup](https://docs.grok.com/build/agents-window/cloud-agent/setup) · [environment.json](https://docs.grok.com/build/agents-window/cloud-agent/configuration-in-code) · [Builds](https://docs.grok.com/build/agents-window/cloud-agent/builds) · [Windows](https://docs.grok.com/build/agents-window/cloud-agent/windows) · [macOS](https://docs.grok.com/build/agents-window/cloud-agent/macos) · [capabilities](https://docs.grok.com/build/agents-window/cloud-agent/capabilities) · [security and network](https://docs.grok.com/build/agents-window/cloud-agent/security-network) · [API endpoints](https://docs.grok.com/build/agents-window/cloud-agent/api/endpoints) · [API keys](https://docs.grok.com/build/agents-window/security/api-keys)

The product changes quickly. When this file and the docs disagree, trust the docs and fix this file.
