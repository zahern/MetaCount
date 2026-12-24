<#
.SYNOPSIS
Create a virtual environment, install MetaCount and check the result.

.DESCRIPTION
See docs/installation.md. Never changes the Python it is started with.

.PARAMETER PythonExecutable
Python to create the environment with. The path may contain spaces.

.PARAMETER PythonArguments
Arguments for PythonExecutable, for example -PythonExecutable py -PythonArguments '-3.12'.

.PARAMETER Dev
Editable install, with the "dev" extra.

.PARAMETER Extras
Extras declared in pyproject.toml.

.PARAMETER VenvPath
Environment to create or reuse. The default is .venv in the repository.

.PARAMETER Smoke
Also fit a small NB2 model at the end.
#>
[CmdletBinding()]
param(
    [string]$PythonExecutable = 'python',
    [string[]]$PythonArguments = @(),
    [switch]$Dev,
    [string[]]$Extras = @(),
    [string]$VenvPath,
    [switch]$Smoke
)
$ErrorActionPreference = 'Stop'

function Stop-Setup([string]$Message, [int]$Code = 1) {
    [Console]::Error.WriteLine("ERROR: $Message")
    exit $Code
}

function Invoke-Step([string]$Failure, [string]$Executable, [string[]]$Arguments) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { Stop-Setup $Failure $LASTEXITCODE }
}

$root = Split-Path -Parent $PSScriptRoot
if (-not $VenvPath) { $VenvPath = Join-Path $root '.venv' }
$VenvPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($VenvPath)
# "powershell -File" passes a,b as one string, so split it here.
$Extras = @($Extras | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
if ($Dev -and $Extras -notcontains 'dev') { $Extras = @('dev') + $Extras }
$extraList = $Extras -join ','

$checkArguments = @(
    (Join-Path $PSScriptRoot 'check_python.py'), '--pyproject', (Join-Path $root 'pyproject.toml')
)
if ($extraList) { $checkArguments += @('--extras', $extraList) }

function Get-Version([string]$Failure, [string]$Executable, [string[]]$Arguments) {
    $found = & $Executable @Arguments @checkArguments
    if ($LASTEXITCODE -eq 3) { Stop-Setup 'Correct -Extras and try again.' }
    if ($LASTEXITCODE -ne 0) { Stop-Setup $Failure }
    return $found
}

function Get-BaseVersion {
    if (-not (Get-Command $PythonExecutable -ErrorAction SilentlyContinue)) {
        Stop-Setup "Python not found: $PythonExecutable. Pass -PythonExecutable with a Python path."
    }
    return Get-Version 'Choose another Python with -PythonExecutable.' $PythonExecutable $PythonArguments
}

$venvPython = Join-Path $VenvPath 'Scripts\python.exe'
if (Test-Path -LiteralPath $VenvPath) {
    # An existing environment is used only if it fits; it is never changed
    # or deleted to make it fit.
    $remedy = 'Move or delete it, or pass -VenvPath with another path.'
    if (-not (Test-Path -LiteralPath (Join-Path $VenvPath 'pyvenv.cfg'))) {
        Stop-Setup "$VenvPath exists but is not a virtual environment. $remedy"
    }
    $runs = $false
    try {
        & $venvPython -c 'pass'
        $runs = $LASTEXITCODE -eq 0
    } catch { $runs = $false }
    if (-not $runs) { Stop-Setup "The Python in $VenvPath does not run. $remedy" }
    $venvVersion = Get-Version "$VenvPath cannot be used. $remedy" $venvPython @()
    & $venvPython -c 'import importlib.util as u, sys; sys.exit(u.find_spec(''pip'') is None)'
    if ($LASTEXITCODE -ne 0) { Stop-Setup "$VenvPath is incomplete: it has no pip. $remedy" }
    if ($PSBoundParameters.ContainsKey('PythonExecutable') -or $PythonArguments) {
        $version = Get-BaseVersion
        if ($version -ne $venvVersion) {
            Stop-Setup "$VenvPath has Python $venvVersion but the chosen Python is $version. $remedy"
        }
    }
    Write-Host "Using existing environment $VenvPath (Python $venvVersion)"
} else {
    $version = Get-BaseVersion
    Write-Host "Creating $VenvPath with Python $version"
    Invoke-Step "Could not create $VenvPath. Delete it before trying again." `
        $PythonExecutable ($PythonArguments + @('-m', 'venv', $VenvPath))
}

$target = if ($extraList) { ".[$extraList]" } else { '.' }
$install = @('-m', 'pip', 'install')
if ($Dev) { $install += '--editable' }
$doctor = @('-m', 'metacountregressor.doctor', '--strict')
if ($Smoke) { $doctor += '--smoke' }
foreach ($extra in $Extras) { $doctor += @('--extra', $extra) }

try {
    Push-Location -LiteralPath $root
    Invoke-Step 'Upgrading pip failed.' $venvPython @('-m', 'pip', 'install', '--upgrade', 'pip')
    Invoke-Step 'pip install failed.' $venvPython ($install + $target)
    Invoke-Step 'pip check found conflicting packages.' $venvPython @('-m', 'pip', 'check')
    # From outside the repository, so that the installed copy is what is checked.
    Set-Location -LiteralPath $VenvPath
    Invoke-Step 'The installation check failed.' $venvPython $doctor
} finally {
    Pop-Location
}
Write-Host "Done. Activate the environment with: & `"$(Join-Path $VenvPath 'Scripts\Activate.ps1')`""
