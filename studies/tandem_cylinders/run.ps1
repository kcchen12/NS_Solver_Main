param(
    [int]$Jobs = 5,
    [string]$Python = "",
    [switch]$Check,
    [string]$Case = "",
    [switch]$AllCases,
    [switch]$SpacingOnly,
    [switch]$OriginalCases,
    [switch]$Overwrite
)
$ErrorActionPreference = "Stop"
$Repo = (Resolve-Path "$PSScriptRoot\..\..").Path
if (-not $Python) {
    $Python = Join-Path $Repo ".venv\Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $Python)) { $Python = "python" }
}
$RunnerArgs = @("$PSScriptRoot\run.py", "--jobs", "$Jobs")
if ($Check) { $RunnerArgs += "--check" }
if ($Case) { $RunnerArgs += @("--case", $Case) }
if ($AllCases) { $RunnerArgs += "--all-cases" }
if ($SpacingOnly) { $RunnerArgs += "--spacing-only" }
if ($OriginalCases) { $RunnerArgs += "--original-cases" }
if ($Overwrite) { $RunnerArgs += "--overwrite" }
& $Python @RunnerArgs
if ($LASTEXITCODE -ne 0) { throw "Tandem-cylinder runner failed. See the per-case logs under output/." }
