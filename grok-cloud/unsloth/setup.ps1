# Prepare a Grok Build cloud machine (Windows) for Unsloth work. Safe to rerun.
# The checkout's own installer builds the venv; this only adds the editable unsloth-zoo and dev tools.
# Usage: setup.ps1 [<repo>=<ref> ...]    refs as in checkout.sh; default: upstream's default branches

$Repos = 'C:\agent\repos'
$RefArgs = $args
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

Step 'Check out'
# By path: a plain `bash` can be WSL's.
$Bash = Join-Path (Split-Path (Split-Path (Get-Command git).Source)) 'bin\bash.exe'
$Checkout = (Join-Path $PSScriptRoot 'checkout.sh') -replace '\\', '/'
Invoke-Native { & $Bash $Checkout @RefArgs }

Step 'Unsloth installer (--local)'
$env:UNSLOTH_SKIP_AUTOSTART = '1'
$env:UNSLOTH_NONINTERACTIVE = '1'
# `$?` too: a script that does not even parse leaves $LASTEXITCODE unset, and that exits 0.
Push-Location (Join-Path $Repos 'unsloth')
try {
    Invoke-Native { powershell -NoProfile -ExecutionPolicy Bypass -Command '$ProgressPreference = ''SilentlyContinue''; & ./install.ps1 --local; if (-not $?) { exit 1 }; exit $LASTEXITCODE' }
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
# Not from $Repos: there `import unsloth` finds the checkout folder, not the package.
Push-Location $env:USERPROFILE
try { Invoke-Native { & $VenvPy (Join-Path $PSScriptRoot 'check.py') } } finally { Pop-Location }
Step "Done: $VenvPy"
