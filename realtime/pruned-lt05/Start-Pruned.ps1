param(
    [ValidateSet('server','text')]
    [string]$Mode='server',
    [string]$Prompt=''
)
$ErrorActionPreference='Stop'
if(-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'run_pruned.sh'))){throw 'Extract the loader next to the pruned GGUF.'}
$mount=(& wsl.exe -d Ubuntu --exec wslpath -u $PSScriptRoot).Trim()
if($LASTEXITCODE -ne 0 -or !$mount.StartsWith('/mnt/')){throw 'WSL path unavailable'}
$entry="$mount/run_pruned.sh"
if($Mode -eq 'text'){
   if($Prompt){& wsl.exe -d Ubuntu --exec bash $entry text $Prompt}
   else{& wsl.exe -d Ubuntu --exec bash $entry text}
}else{
   if(Get-NetTCPConnection -State Listen -LocalPort 19096 -ErrorAction SilentlyContinue){throw 'Test port 19096 already occupied'}
   & wsl.exe -d Ubuntu --exec bash $entry
}
if($LASTEXITCODE){throw "The local runtime returned exit code $LASTEXITCODE."}
