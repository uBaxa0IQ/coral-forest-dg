param([switch]$Print)

$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
    $nirName = if ($Print) { 'report-print' } else { 'report' }
    $nirBuild = if ($Print) { 'build/print' } else { 'build' }
    # Keep auxiliary files for the two editions separate.
    New-Item -ItemType Directory -Force -Path "$nirBuild/manuscript" | Out-Null
    $nirReportTex=Get-Command pdflatex -ErrorAction Stop
    $nirOptions=@('-no-shell-escape','-interaction=nonstopmode','-halt-on-error',"-output-directory=$nirBuild")
    if ((& $nirReportTex.Source --version | Select-Object -First 1) -match 'MiKTeX') {
        $nirOptions=@('--disable-installer')+$nirOptions
    }
    foreach ($nirPass in 1..3) {
        & $nirReportTex.Source @nirOptions "$nirName.tex" *> "$nirBuild/pass-$nirPass.log"
        if ($LASTEXITCODE -ne 0) { Get-Content "$nirBuild/pass-$nirPass.log" -Tail 30; throw "LaTeX pass $nirPass failed" }
    }
    Copy-Item -LiteralPath "$nirBuild/$nirName.pdf" -Destination "$nirName.pdf" -Force
    Write-Output (Join-Path $PSScriptRoot "$nirName.pdf")
} finally { Pop-Location }
