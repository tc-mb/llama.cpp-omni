$ErrorActionPreference="Stop"
if (!(Get-NetTCPConnection -State Listen -LocalPort 19095 -ErrorAction SilentlyContinue)) {
    & "$PSScriptRoot/start.ps1"
}
if (!(Get-NetTCPConnection -State Listen -LocalPort 8066 -ErrorAction SilentlyContinue)) {
    & "$PSScriptRoot/gateway.ps1"
}
if (!(Get-Process cpm-harness -ErrorAction SilentlyContinue)) {
    Start-Process (Join-Path $env:LOCALAPPDATA 'Programs\CPM-o Desktop\cpm-harness.exe')
}
