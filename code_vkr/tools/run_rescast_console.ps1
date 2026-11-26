param([string]$RunId = 'rescast_climate_v2')
$ErrorActionPreference = 'Stop'
if ($RunId -notmatch '^[A-Za-z0-9_-]+$') { throw 'Invalid run ID' }
$VkrWorkspace = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$VkrPython = Join-Path $VkrWorkspace '.venv\Scripts\python.exe'
$VkrTool = Join-Path $VkrWorkspace 'tools\run_scenario_study.py'
$VkrLog = Join-Path $VkrWorkspace ('runs\' + $RunId + '.console.log')
$Host.UI.RawUI.WindowTitle = 'VKR | ResCast climate transfer | ' + $RunId
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONIOENCODING = 'utf-8'
Write-Host 'ResCast: five climate domains, future-quarter 24-hour forecasts.' -ForegroundColor Cyan
Write-Host 'Raw authoritative building IDs; native static categories; 168h normalized history.'
Write-Host '60 screening + 20 refined + 20 final fits. Preparation and timing come first.'
Write-Host 'Same RunId resumes checkpoints. Other shards are reserved for later confirmation.'
& $VkrPython -u $VkrTool --workspace $VkrWorkspace --study frontier --run-id $RunId --phase all 2>&1 | Tee-Object -FilePath $VkrLog -Append
if ($LASTEXITCODE -ne 0) { throw "ResCast study failed: $LASTEXITCODE. See $VkrLog" }
Write-Host 'COMPLETE. This window stays open.' -ForegroundColor Green
