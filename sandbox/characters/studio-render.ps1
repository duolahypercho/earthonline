# SPDX-License-Identifier: Apache-2.0
param([Parameter(Mandatory)][string]$PrivateRoot,
      [Parameter(Mandatory)][string]$Python,
      [Parameter(Mandatory)][string]$Binary,
      [Parameter(Mandatory)][string]$Card,
      [Parameter(Mandatory)][string]$Output)
$ErrorActionPreference = 'Stop'
if ($PSVersionTable.PSVersion.Major -lt 7) { throw 'Use PowerShell 7 for guarded studio capture.' }
Set-Location "$PSScriptRoot/../../native"
& "$PSScriptRoot/../../../Use-EarthGpu.ps1" {
    Push-Location "$PrivateRoot/sandbox/preflight16/native"
    try {
        & $Python -I -B "$PrivateRoot/sandbox/game-preflight.py"
        if ($LASTEXITCODE) { throw 'Shared engine unavailable for isolated rendering.' }
    } finally { Pop-Location }
    # The native renderer retains camera instance indices only in clip mode.
    # Group films with a phone need those indices to verify the prop draw.
    $session = Get-Content -LiteralPath $Card -Raw -Encoding UTF8 | ConvertFrom-Json -AsHashtable
    $captureOptions = @()
    foreach ($route in $session.studio_group.routes) {
        if ($null -ne $route.read_screen) {
            $captureOptions = @('--clip')
            break
        }
    }
    & $Binary $Card $Output @captureOptions
    if ($LASTEXITCODE) { throw "Studio render failed ($LASTEXITCODE)" }
}
