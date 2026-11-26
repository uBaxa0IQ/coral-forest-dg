param([string]$RunId = 'baseline_source_v1')

$ErrorActionPreference = 'Stop'
if ($RunId -notmatch '^[A-Za-z0-9_-]+$') { throw 'Invalid run ID' }
$VkrWorkspace = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$VkrPython = Join-Path $VkrWorkspace '.venv\Scripts\python.exe'
$VkrTool = Join-Path $VkrWorkspace 'tools\run_baseline_study.py'
$VkrLog = Join-Path $VkrWorkspace ('runs\' + $RunId + '.console.log')
$Host.UI.RawUI.WindowTitle = 'VKR | Source-tuned baselines | ' + $RunId
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONIOENCODING = 'utf-8'
Write-Host 'BDG2: LightGBM / CatBoost / HistGBDT; 12 outer sites, source-only tuning.' -ForegroundColor Cyan
Write-Host '864 screening fits + 216 refined fits + 72 final fits. Full 2017 external test, matched seen/unseen hours.'
Write-Host 'Completed jobs are saved; Ctrl+C interrupts the run.'
& $VkrPython -u $VkrTool --workspace $VkrWorkspace --run-id $RunId --phase all 2>&1 | Tee-Object -FilePath $VkrLog -Append
if ($LASTEXITCODE -ne 0) { throw "Run failed: $LASTEXITCODE. See $VkrLog" }
Write-Host 'COMPLETE. This window stays open.' -ForegroundColor Green
