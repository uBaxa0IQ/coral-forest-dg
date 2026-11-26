param([string]$RunId = 'scenario_survey_v1')
$ErrorActionPreference = 'Stop'
if ($RunId -notmatch '^[A-Za-z0-9_-]+$') { throw 'Invalid run ID' }
$VkrWorkspace = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$VkrPython = Join-Path $VkrWorkspace '.venv\Scripts\python.exe'
$VkrTool = Join-Path $VkrWorkspace 'tools\run_scenario_study.py'
$VkrLog = Join-Path $VkrWorkspace ('runs\' + $RunId + '.console.log')
$Host.UI.RawUI.WindowTitle = 'VKR | Benchmark survey | ' + $RunId
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONIOENCODING = 'utf-8'
Write-Host 'BDG2 benchmark survey: new sites / new usage types; 1h / fixed-origin next 24h.' -ForegroundColor Cyan
Write-Host 'Target buildings excluded from BOTH controls; normalized LightGBM; source-only tuning.'
Write-Host '432 screening + 144 refined + 144 final fits. Preparation and source timing come first.'
Write-Host 'Checkpoints are saved. Ctrl+C interrupts; restart with the same RunId to resume.'
& $VkrPython -u $VkrTool --workspace $VkrWorkspace --run-id $RunId --phase all 2>&1 | Tee-Object -FilePath $VkrLog -Append
if ($LASTEXITCODE -ne 0) { throw "Survey failed: $LASTEXITCODE. See $VkrLog" }
Write-Host 'COMPLETE. This window stays open.' -ForegroundColor Green
