param(
    [Parameter(Position=0)][string]$Text="",
    [string]$Image,
    [string]$Audio
)
$ErrorActionPreference='Stop'
function LinuxPath([string]$File) {
    if (-not $File) { return '' }
    $realPath=(Resolve-Path -LiteralPath $File).Path
    wsl.exe -d Ubuntu -- wslpath -a -u ($realPath.Replace('\','/'))
}
if (-not ($Text -or $Image -or $Audio)) { throw 'Pass a prompt, -Image or -Audio.' }
wsl.exe -d Ubuntu --cd ~ --exec test -s minicpm55/ready
if ($LASTEXITCODE) { throw 'The model is still loading or offline. Check startup.log.' }
$imgPath=LinuxPath $Image
$audioPath=LinuxPath $Audio
wsl.exe -d Ubuntu -- python3 /mnt/d/llama-omni-models/runtime/client.py $Text $imgPath $audioPath
if ($LASTEXITCODE) { throw 'Request failed.' }
