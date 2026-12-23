# Prepare a Grok Build cloud machine (Windows) for Unsloth work. Safe to rerun.
# The checkout's own installer builds the venv; this only adds the fork overlay and dev tools.
# Usage: setup.ps1 [repos-dir]    (default: C:\agent\repos)
param([string]$Repos = 'C:\agent\repos')

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$StudioHome = if ($env:UNSLOTH_STUDIO_HOME) { $env:UNSLOTH_STUDIO_HOME } else { Join-Path $env:USERPROFILE '.unsloth\studio' }
$VenvPy = Join-Path $StudioHome 'unsloth_studio\Scripts\python.exe'
$Timer = [Diagnostics.Stopwatch]::StartNew()

function Step([string]$Name) { Write-Host ("`n==> [{0:N0}s] {1}" -f $Timer.Elapsed.TotalSeconds, $Name) }

# PowerShell carries on after a native command fails, so check each one.
function Invoke-Native([scriptblock]$Command) {
    & $Command
    if ($LASTEXITCODE -ne 0) { throw "exit code ${LASTEXITCODE}: $Command" }
}

Step 'Submodules'
foreach ($repo in Get-ChildItem $Repos -Directory) {
    if (Test-Path (Join-Path $repo.FullName '.gitmodules')) {
        Invoke-Native { git -C $repo.FullName submodule update --init --recursive --depth 1 }
    }
}

Step 'Unsloth installer (--local)'
$env:UNSLOTH_SKIP_AUTOSTART = '1'
$env:UNSLOTH_NONINTERACTIVE = '1'
Push-Location (Join-Path $Repos 'unsloth')
try {
    Invoke-Native { powershell -NoProfile -ExecutionPolicy Bypass -Command '$ProgressPreference = ''SilentlyContinue''; & ./install.ps1 --local; exit $LASTEXITCODE' }
} finally { Pop-Location }

# The installer may have just added uv to the user PATH, which this process does not see.
$env:Path = @(
    (Join-Path $env:USERPROFILE '.local\bin')
    $env:Path
    [Environment]::GetEnvironmentVariable('Path', 'User')
    [Environment]::GetEnvironmentVariable('Path', 'Machine')
) -join ';'

Step 'Editable unsloth-zoo and dev dependencies'
Invoke-Native { uv pip install --python $VenvPy --no-deps -e (Join-Path $Repos 'unsloth-zoo') }
# pytest 9.2.0 breaks later torch config reads after a monkeypatch undo.
Invoke-Native { uv pip install --python $VenvPy 'pytest<9.2' pytest-asyncio pytest-xdist pytest-timeout httpx ruff modelscope playwright }

Step 'Playwright Chromium'
Invoke-Native { & $VenvPy -m playwright install chromium }

Step 'Check'
$Check = Join-Path $env:TEMP 'unsloth_env_check.py'
@'
import importlib.metadata as md, platform, sys
import torch, unsloth, unsloth_zoo  # unsloth_zoo refuses to load before unsloth
print("python", platform.python_version(), sys.executable)
print("unsloth-zoo from", unsloth_zoo.__file__)
for name in ("unsloth", "unsloth-zoo", "torch", "transformers", "pytest", "playwright"):
    try:
        print(name, md.version(name))
    except md.PackageNotFoundError:
        print(name, "not installed")
print("cuda", torch.cuda.is_available())
'@ | Set-Content -Encoding ASCII $Check
# Not from $Repos: there `import unsloth` finds the checkout folder, not the package.
Push-Location $env:USERPROFILE
try { Invoke-Native { & $VenvPy $Check } } finally { Pop-Location }
Step "Done: $VenvPy"
