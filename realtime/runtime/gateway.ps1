$ErrorActionPreference='Stop'
$node = Join-Path $env:LOCALAPPDATA 'Programs\CPM-o Desktop\cpm-node.exe'
$runtime = $PSScriptRoot
Start-Process -FilePath $node -ArgumentList "$runtime\gateway.cjs" -WorkingDirectory $runtime -WindowStyle Hidden -RedirectStandardOutput "$runtime\gateway.log" -RedirectStandardError "$runtime\gateway-error.log"
