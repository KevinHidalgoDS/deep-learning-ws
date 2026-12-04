<#
.SYNOPSIS
Ejecuta el pipeline completo de extremo a extremo desde la raíz del repositorio.

.DESCRIPTION
Encadena en orden:
  src.data.make_dataset -> src.data.preprocess -> src.features.build_features ->
  src.models.train_model -> src.models.optimize -> src.models.predict_model ->
  src.visualization.visualize

.PARAMETER Config
Archivo YAML de configuración (por defecto: config\config.yaml).

.PARAMETER SkipIngest
Omite src.data.make_dataset para reutilizar el snapshot más reciente en data\raw\.

.PARAMETER SkipOptimize
Omite src.models.optimize (requiere un campeón ya exportado en models\trained\).

.PARAMETER SkipVisualize
Omite src.visualization.visualize.

.PARAMETER PythonBin
Ruta opcional al ejecutable de Python.
#>
[CmdletBinding()]
param(
    [string]$Config = "config\config.yaml",
    [switch]$SkipIngest,
    [switch]$SkipOptimize,
    [switch]$SkipVisualize,
    [string]$PythonBin = ""
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot

if ([System.IO.Path]::IsPathRooted($Config)) {
    $ConfigPath = $Config
} else {
    $ConfigPath = Join-Path $ProjectRoot $Config
}

if (-not (Test-Path -LiteralPath $ConfigPath -PathType Leaf)) {
    throw "No se encontró el archivo de configuración: $ConfigPath"
}

if ($PythonBin) {
    $PythonCmd = $PythonBin
} elseif (Test-Path -LiteralPath (Join-Path $ProjectRoot ".venv\Scripts\python.exe")) {
    $PythonCmd = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $PythonCmd = "python"
} else {
    throw "No se encontró un intérprete de Python."
}

function Invoke-PipelineStep {
    param(
        [string]$Label,
        [string]$Module
    )
    Write-Host "==> $Label"
    & $PythonCmd -m $Module --config $ConfigPath
    if ($LASTEXITCODE -ne 0) {
        throw "Falló el paso '$Module' con código de salida $LASTEXITCODE."
    }
}

Push-Location $ProjectRoot
try {
    if (-not $SkipIngest) {
        Invoke-PipelineStep "1/7 Ingesta de datos (src.data.make_dataset)" "src.data.make_dataset"
    } else {
        Write-Host "==> 1/7 Ingesta omitida (-SkipIngest)"
    }

    Invoke-PipelineStep "2/7 Preprocesamiento causal (src.data.preprocess)" "src.data.preprocess"
    Invoke-PipelineStep "3/7 Ingeniería de características (src.features.build_features)" "src.features.build_features"
    Invoke-PipelineStep "4/7 Entrenamiento base (src.models.train_model)" "src.models.train_model"

    if (-not $SkipOptimize) {
        Invoke-PipelineStep "5/7 Optimización Optuna y campeón (src.models.optimize)" "src.models.optimize"
    } else {
        Write-Host "==> 5/7 Optimización omitida (-SkipOptimize)"
    }

    Invoke-PipelineStep "6/7 Evaluación fuera de muestra (src.models.predict_model)" "src.models.predict_model"

    if (-not $SkipVisualize) {
        Invoke-PipelineStep "7/7 Figuras e interpretabilidad (src.visualization.visualize)" "src.visualization.visualize"
    } else {
        Write-Host "==> 7/7 Visualización omitida (-SkipVisualize)"
    }

    Write-Host "Pipeline completado exitosamente."
} finally {
    Pop-Location
}
