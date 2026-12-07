<#
.SYNOPSIS
    Removes the Maestro Unified Daemon installation. Optionally preserves logs.
#>

[CmdletBinding()]
param(
    [string]$InstallRoot = "C:\Ase_RamHeart\maestro_unified",
    [string]$TaskName    = "Maestro Unified Daemon",
    [switch]$KeepLogs
)

$ErrorActionPreference = "SilentlyContinue"

Write-Host "Stopping scheduled task '$TaskName'..."
Stop-ScheduledTask    -TaskName $TaskName
Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false

Write-Host "Killing daemon process if running..."
taskkill /im maestro_unified_daemon.exe /f 2>$null | Out-Null
Start-Sleep -Milliseconds 500

if (Test-Path $InstallRoot) {
    if ($KeepLogs -and (Test-Path (Join-Path $InstallRoot "Logs"))) {
        $backup = Join-Path $env:TEMP ("maestro_logs_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
        Copy-Item (Join-Path $InstallRoot "Logs") $backup -Recurse -Force
        Write-Host "Logs preserved at: $backup"
    }
    Remove-Item $InstallRoot -Recurse -Force
    Write-Host "Removed $InstallRoot"
}

Write-Host "Done."
