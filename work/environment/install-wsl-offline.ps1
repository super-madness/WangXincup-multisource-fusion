$ErrorActionPreference = 'Stop'
$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) { throw 'Run with administrator privileges using Windows PowerShell.' }
$packages = @(Get-ChildItem -LiteralPath $PSScriptRoot -Filter '*.msixbundle' -File)
if ($packages.Count -ne 1) { throw 'Expected exactly one downloaded official WSL MSIX bundle.' }
$package = $packages[0]
$expectedSha256 = '98cb1219de93ceb8ec59ee136f7019f6f2078f23d61d04540e6db546a52b93a5'
if ((Get-FileHash -LiteralPath $package.FullName -Algorithm SHA256).Hash -ne $expectedSha256) { throw 'WSL installer hash differs from the verified winget manifest.' }
$statusPath = Join-Path $PSScriptRoot 'wsl-offline-status.json'
$result = @{ status='running'; started=(Get-Date).ToString('o') }
$result | ConvertTo-Json | Set-Content -LiteralPath $statusPath -Encoding utf8
Start-Transcript -LiteralPath (Join-Path $PSScriptRoot 'wsl-offline.log') -Append
try {
    Add-AppxPackage -Path $package.FullName -ErrorAction Stop
    $result.status = 'installed'
} catch {
    $result.status = 'failed'
    $result.message = $_.Exception.Message
    Write-Output $_
} finally {
    $result.finished = (Get-Date).ToString('o')
    $result | ConvertTo-Json | Set-Content -LiteralPath $statusPath -Encoding utf8
    Stop-Transcript
}
