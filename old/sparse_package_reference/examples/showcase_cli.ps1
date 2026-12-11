# Showcase the command-line setup wizard.
#
# Run from PowerShell:
#   powershell -ExecutionPolicy Bypass -File examples\showcase_cli.ps1
#
# The interactive wizard itself is:
#   python -m metacount_copilot
#
# This script demonstrates the non-interactive --auto path, then leaves you
# at the command needed for the interactive version.

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "=============================================================="
Write-Host "1. Create the Example 16-3 demo CSV"
Write-Host "=============================================================="
python "$here\make_demo_data.py"

Write-Host ""
Write-Host "=============================================================="
Write-Host "2. Non-interactive setup + tiny Delphos RL search"
Write-Host "=============================================================="
Write-Host "Command:"
Write-Host "  python -m metacount_copilot --auto --data ...\.._demo_data.csv ``"
Write-Host "      --response FREQ --family count --id-col ID --offset-col OFFSET ``"
Write-Host "      --variables 'include WIDTH, SLOPE' --algo delphos_rl ``"
Write-Host "      --max-iter 2 --R 5 --run --diagnose"
Write-Host ""

python -m metacount_copilot --auto `
    --data "$here\_demo_data.csv" `
    --response FREQ `
    --family count `
    --id-col ID `
    --offset-col OFFSET `
    --variables "include WIDTH, SLOPE" `
    --constraints "no random on URB, GRADEBR; allow random CURVES lognormal" `
    --algo delphos_rl `
    --max-iter 2 `
    --R 5 `
    --run `
    --diagnose `
    --output-dir "$here\..\metacount_results"

Write-Host ""
Write-Host "=============================================================="
Write-Host "3. Interactive wizard"
Write-Host "=============================================================="
Write-Host "Run this to drive the setup yourself:"
Write-Host ""
Write-Host "  python -m metacount_copilot"
Write-Host ""
Write-Host "Useful commands inside the wizard:"
Write-Host "  /start PATH   /spec   /constraints   /run   /diagnose"
Write-Host "  /apply        /rerun  /save PATH      /load PATH   /help"
