$ErrorActionPreference = 'Stop'
$statusPath = Join-Path $PSScriptRoot 'wsl-install-status.json'
$logPath = Join-Path $PSScriptRoot 'wsl-install.log'
$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) { throw 'Run this installer with administrator privileges.' }
$result = @{ status = 'running'; started = (Get-Date).ToString('o'); exit_code = $null }
$result | ConvertTo-Json | Set-Content -LiteralPath $statusPath -Encoding utf8
Start-Transcript -LiteralPath $logPath -Append
try {
    & "$env:SystemRoot\System32\wsl.exe" --install --no-distribution --web-download
    $result.exit_code = $LASTEXITCODE
    $result.status = if ($LASTEXITCODE -eq 0) { 'command_succeeded' } else { 'command_failed' }
} catch {
    $result.status = 'error'
    $result.message = $_.Exception.Message
} finally {
    $result.finished = (Get-Date).ToString('o')
    $result | ConvertTo-Json | Set-Content -LiteralPath $statusPath -Encoding utf8
    Stop-Transcript
}
