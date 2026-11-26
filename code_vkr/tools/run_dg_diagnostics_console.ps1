param([string]$RunId = 'dg_diagnostics_v1')
$ErrorActionPreference = 'Stop'
if ($RunId -notmatch '^[A-Za-z0-9_-]+$') { throw 'Invalid run ID' }
$VkrWorkspace = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$VkrPython = Join-Path $VkrWorkspace '.venv\Scripts\python.exe'
$VkrTool = Join-Path $VkrWorkspace 'tools\run_dg_diagnostics.py'
$VkrLog = Join-Path $VkrWorkspace ('runs\' + $RunId + '.console.log')
$Host.UI.RawUI.WindowTitle = 'VKR | DG diagnostics | ' + $RunId
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONIOENCODING = 'utf-8'
Write-Host 'DG diagnostics: saved models only, no training or parameter search.' -ForegroundColor Cyan
Write-Host 'All methods: paired building/site errors. Regimes: normalized LightGBM and CatBoost/Gator.'
& $VkrPython -u $VkrTool --run-id $RunId --workers 2 2>&1 | Tee-Object -FilePath $VkrLog -Append
if ($LASTEXITCODE -ne 0) { throw "Diagnostics failed: $LASTEXITCODE. See $VkrLog" }
Write-Host 'COMPLETE. This window stays open.' -ForegroundColor Green
