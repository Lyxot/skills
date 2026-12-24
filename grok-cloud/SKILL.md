---
name: grok-cloud
description: Use Grok Build (formerly Cursor) cloud machines - Ubuntu, Windows and macOS VMs with a terminal and a desktop - to run tests, builds, installers and live UI checks away from this machine. Use when work needs an OS this machine is not, a clean install, a real desktop on Windows, macOS or Linux, or should not load this machine; and when creating, updating or debugging a saved cloud environment. Driven through the user's logged-in Chrome. Covers starting an agent on the right environment, briefing it, its terminal and desktop, maintaining environments, and the limits. No GPU compute - use `colab` for CUDA.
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

## Use the user's Chrome

Everything happens at https://cursor.com/agents and https://grok.com/dashboard/cloud-agents, **in the user's own Chrome, which is logged in**. Use the Claude in Chrome tools (`mcp__claude-in-chrome__*`). Do not use the browser inside the Claude app (`mcp__Claude_Browser__*`), Playwright or another fresh browser: they have no login. Do not use the Cloud Agents API either: it needs a key and prepaid credits, while agents started in the browser use the plan's allowance.

If Chrome is not connected or shows a login page, ask the user to connect the extension or sign in. Never sign in for them. If you have no Chrome tools at all, say so and stop.

**Use your own new tab, and close it when you finish.** Other agents and the user work in the same Chrome.

- Open one with `tabs_create_mcp`, note its `tabId`, and pass that ID in every call. Never reuse a tab that was already there, even one showing the same page.
- Close it with `tabs_close_mcp` when you finish, also when the work failed. Close only tabs you created.
- Closing the tab does not stop the cloud agent. For a long run, note the agent's URL, close the tab, and open a new one to read the result.

### Start an agent

1. Open https://cursor.com/agents and click the environment name above the message box.
2. Pick the saved environment by name. That also fixes the OS; picking bare repositories starts an unprepared Ubuntu machine.
3. **Take a screenshot before typing the brief.** The picker keeps the last environment used, and text typed while its menu is closed becomes the prompt.
4. Type the brief as one line, because Enter sends it. Send it with Enter.
5. Note the agent's URL, `https://cursor.com/agents/bc-...`: it is how you come back.

### Follow it

- While it works, the send button is a stop button. Read the result with `get_page_text`, not from screenshots. Wait about 6 seconds after opening the page: read too early, it returns only the sidebar.
- Do not sit and watch: do other work, then open its URL again and read it. Pages go stale, so reload before concluding that nothing happened.
- **Finished means the agent stopped, not that the tests passed**: read the result.
- Send follow-ups in the same chat for related steps: the machine keeps its files. Start separate agents for independent work or different systems.
- The right panel has **Terminal** and **Desktop**, on the same machine the agent uses. Use them for UI checks, to watch an app live, or to poke at a failure by hand.
- Screenshots and recordings the agent saves as artifacts show in the chat. Downloading a file to the user's computer needs their yes.
- When you are done, archive the chat: `…` at the top right → **Archive**. Archive only chats you started.

## Brief

The agent starts with no knowledge of your conversation. Begin with these rules:

```text
Do the work on this machine, in the environment already set up here; run the commands, do not reason about what they would do. Do not commit, push, open pull requests, or change code beyond the task. Never print, log or screenshot secret values; refer to secrets by name. In your final message give, for each step, the exact command, its exit code and the relevant raw output, and say plainly what failed or was not run. Save screenshots and long logs as artifacts.
```

Then say:

1. **Which code**: the exact repository and ref to check out, and to report the commit it got.
2. **Which commands**, in order, verbatim. It is a new shell on a machine you have not seen, so use absolute paths.
3. **What to do on failure**: normally "report the output and go on; do not fix anything".
4. **What to report**: exit codes, the summary line, failing test names with tracebacks, versions.
5. **For UI work**: which screens, what to click, what to capture as an artifact.

Treat its report as a claim. For anything that matters ask for the raw output, or open the terminal and look.

## Create and maintain an environment

Keep the setup script in a repository and make the environment's `install` a one-liner that fetches and runs it. Then changing the setup means pushing the script and starting a Build, never editing the environment.

Record each environment in a JSON file such as [unsloth/environments.json](unsloth/environments.json): name, repositories, platform and install script. Nothing reads that file; it is the copy to paste from and to compare with, so change it together with the dashboard. Print an install script ready to paste with `jq -r '.[] | select(.name=="NAME") | .environment.install' FILE`.

On the [dashboard](https://grok.com/dashboard/cloud-agents) → **Environments**:

- **Create:** **New environment** → repositories, name, platform → **Skip & save**, then turn on **Install script** in its page and paste it.
- **Build after changing the setup script:** the environment's page → **Trigger build**. It defaults to a draft, which agents do not start from; turn that off.
- **Check a Build:** the **Builds** list on the same page has its status, duration and log. Saving a changed configuration starts one by itself.

Rules:

- Test a changed script on a running agent first (`bash setup.sh`), then push and Build. An agent keeps its old Build when the newest one fails, so a broken script shows up as stale code, not as an error.
- An install script must be safe to rerun, must not wait for input, and must fail loudly: check `$LASTEXITCODE` in PowerShell.
- Personal secrets reach agents, not Builds, and only agents started after the secret was added. The user adds them under [Secrets](https://grok.com/dashboard/cloud-agents/secrets/personal).
- An agent that ends in `ERROR` without a message: open its page, which shows the reason.
- Deleting an environment or agent cannot be undone. Ask the user.

## Limits

- **The weekly allowance is small and shared by every agent.** `Weekly usage limit reached` under the chat means no agent starts until it resets: do not buy credits or retry, use `colab` or run locally. Prefer `colab` for anything that runs on Linux.
- No CUDA on any system. macOS has a virtual GPU: Metal works with about 7 GB. The chip varies, so compare numerics only within one machine, and never use its timings.
- Windows and macOS are in beta. macOS can be out of capacity (`No capacity is available`): retry later. No Docker on macOS.
- Processes stop when an agent goes idle and its machine sleeps; files stay. Start servers again after a pause.
- A machine is not permanent (macOS: 7 days at most). Copy out what you need as artifacts.
- Grok and Composer models use the plan's weekly allowance, [third-party models](https://docs.grok.com/build/agents-window/models-and-pricing) prepaid credits, which are the user's to buy. Leave the model on Auto unless there is a reason.

## Docs

[Overview](https://docs.grok.com/build/agents-window/cloud-agent) · [setup](https://docs.grok.com/build/agents-window/cloud-agent/setup) · [environment.json](https://docs.grok.com/build/agents-window/cloud-agent/configuration-in-code) · [Builds](https://docs.grok.com/build/agents-window/cloud-agent/builds) · [Windows](https://docs.grok.com/build/agents-window/cloud-agent/windows) · [macOS](https://docs.grok.com/build/agents-window/cloud-agent/macos) · [capabilities](https://docs.grok.com/build/agents-window/cloud-agent/capabilities) · [security and network](https://docs.grok.com/build/agents-window/cloud-agent/security-network)

The product changes quickly. When this file and the docs disagree, trust the docs and fix this file.
