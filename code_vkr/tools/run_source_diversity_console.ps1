param([string]$RunId = 'source_diversity_v1')
$ErrorActionPreference = 'Stop'
if ($RunId -notmatch '^[A-Za-z0-9_-]+$') { throw 'Invalid run ID' }
$VkrWorkspace = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$VkrPython = Join-Path $VkrWorkspace '.venv\Scripts\python.exe'
$VkrTool = Join-Path $VkrWorkspace 'tools\run_scenario_study.py'
$VkrLog = Join-Path $VkrWorkspace ('runs\' + $RunId + '.console.log')
$Host.UI.RawUI.WindowTitle = 'VKR | 3 vs 11 source sites | ' + $RunId
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONIOENCODING = 'utf-8'
Write-Host 'BDG2 source diversity: 3 vs 11 source sites, fixed-origin next-day forecast.' -ForegroundColor Cyan
Write-Host 'Two metadata-only partitions; same 150 training buildings and <=180k rows per model.'
Write-Host '240 screening + 80 refined + 40 final fits. Existing 500k-row reference is reused.'
Write-Host 'Source-only timing precedes training. Checkpoints are saved; same RunId resumes.'
& $VkrPython -u $VkrTool --workspace $VkrWorkspace --study diversity --run-id $RunId --phase all 2>&1 | Tee-Object -FilePath $VkrLog -Append
if ($LASTEXITCODE -ne 0) { throw "Source diversity failed: $LASTEXITCODE. See $VkrLog" }
Write-Host 'COMPLETE. This window stays open.' -ForegroundColor Green
