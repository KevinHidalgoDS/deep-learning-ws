<#
.SYNOPSIS
Inicializa el entorno virtual en Windows PowerShell y verifica la estructura de carpetas.

.PARAMETER PythonBin
Ejecutable de Python >= 3.14 (por defecto: python).

.PARAMETER SkipInstall
Si se especifica, omite la instalación de requirements.txt dentro de .venv.
#>
[CmdletBinding()]
param(
    [string]$PythonBin = "python",
    [switch]$SkipInstall
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$VenvPath = Join-Path $ProjectRoot ".venv"
$VenvPython = Join-Path $VenvPath "Scripts\python.exe"

if (-not (Get-Command $PythonBin -ErrorAction SilentlyContinue)) {
    throw "No se encontró Python en '$PythonBin'."
}

& $PythonBin -c "import sys; sys.exit(sys.version_info < (3, 14))"
if ($LASTEXITCODE -ne 0) {
    throw "Se requiere Python 3.14 o superior."
}

$Directories = @(
    "config",
    "data\raw",
    "data\interim",
    "data\processed",
    "data\external",
    "models\trained",
    "models\checkpoints",
    "reports\figures",
    "src",
    "tests",
    "docs",
    "dashboards",
    "notebooks",
    "scripts"
)

foreach ($Directory in $Directories) {
    $FullPath = Join-Path $ProjectRoot $Directory
    if (-not (Test-Path -LiteralPath $FullPath -PathType Container)) {
        New-Item -ItemType Directory -Path $FullPath -Force | Out-Null
    }
}

if (-not (Test-Path -LiteralPath $VenvPython -PathType Leaf)) {
    & $PythonBin -m venv $VenvPath
    if ($LASTEXITCODE -ne 0) {
        throw "No se pudo crear el entorno virtual en '$VenvPath'."
    }
}

if (-not $SkipInstall) {
    $Requirements = Join-Path $ProjectRoot "requirements.txt"
    & $VenvPython -m pip install --requirement $Requirements
    if ($LASTEXITCODE -ne 0) {
        throw "Falló la instalación de dependencias desde '$Requirements'."
    }
}

foreach ($Directory in $Directories) {
    $FullPath = Join-Path $ProjectRoot $Directory
    if (-not (Test-Path -LiteralPath $FullPath -PathType Container)) {
        throw "No se pudo verificar el directorio '$Directory'."
    }
}

Write-Host "Entorno listo en $VenvPath; estructura del proyecto verificada."
