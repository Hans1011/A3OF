param([string]$Mode='full',[string]$OutputDirectory=(Join-Path $PSScriptRoot ('runs\analysis_'+(Get-Date -Format 'yyyyMMdd_HHmmss'))),[string]$Python='')
$ErrorActionPreference='Stop'
$machinePath=Join-Path $HOME '.config\a3of\runtime.json'
if(-not $Python -and $env:A3OF_SCIENTIFIC_PYTHON){$Python=$env:A3OF_SCIENTIFIC_PYTHON}
if(-not $Python -and (Test-Path -LiteralPath $machinePath)){$Python=(Get-Content -LiteralPath $machinePath -Raw | ConvertFrom-Json).scientific_python}
if(-not $Python){$Python='python'}
& $Python -B -X utf8 (Join-Path $PSScriptRoot 'shap_analysis\pipeline.py') --mode $Mode --output $OutputDirectory
if($LASTEXITCODE -ne 0){throw 'SHAP analysis failed; inspect the saved process output.'}
