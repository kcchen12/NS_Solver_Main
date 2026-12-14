param([string]$Python = "")

$ErrorActionPreference = "Stop"
$Repo = (Resolve-Path "$PSScriptRoot\..\..").Path
if (-not $Python) {
    $Python = Join-Path $Repo ".venv\Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $Python)) { $Python = "python" }
}

& $Python "$PSScriptRoot\regenerate_drag_plots.py"
if ($LASTEXITCODE -ne 0) { throw "Drag plot regeneration failed for one or more cases." }
