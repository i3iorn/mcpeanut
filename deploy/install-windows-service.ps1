#requires -RunAsAdministrator
<#
.SYNOPSIS
    Install the mcpeanut background daemon as a Windows service.

.DESCRIPTION
    mcpeanut's daemon runs in the foreground and does not implement the
    Windows service control protocol, so it cannot be registered with
    `sc.exe` directly. This script installs it via NSSM (Non-Sucking
    Service Manager), which wraps any foreground process as a service.

    Install NSSM first: https://nssm.cc/
    Then run: .\install-windows-service.ps1 -Workspace C:\mcpeanut

.PARAMETER Workspace
    Workspace directory the daemon owns.

.PARAMETER Name
    Service name (default: mcpeanut-daemon).

.PARAMETER DisplayName
    Service display name.

#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$Workspace,

    [string]$Name = "mcpeanut-daemon",

    [string]$DisplayName = "mcpeanut Background Daemon"
)

$nssm = Get-Command "nssm" -ErrorAction SilentlyContinue
if (-not $nssm) {
    Write-Error "NSSM is not installed. Download from https://nssm.cc/ and add it to PATH."
    exit 1
}

$mcpeanut = Get-Command "mcpeanut" -ErrorAction SilentlyContinue
if (-not $mcpeanut) {
    Write-Error "mcpeanut is not installed or not on PATH."
    exit 1
}

# Resolve workspace to an absolute path.
$workspace = Resolve-Path $Workspace

# NSSM install: nssm install <name> <exe> [args...]
& nssm install $Name $mcpeanut.Source "daemon" "start" "--foreground" "--workspace" $workspace

# Set the service description.
& nssm set $Name Description "mcpeanut background agent — validates coding tasks and surfaces disturbances."

# Restart on failure, wait 5 seconds between attempts.
& nssm set $Name Restart 5

Write-Host "Installed Windows service '$Name' for mcpeanut daemon."
Write-Host "Start it with:  sc start $Name"
Write-Host "Stop it with:   sc stop $Name"
