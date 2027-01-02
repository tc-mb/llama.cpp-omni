$ErrorActionPreference='Stop'
$runtime='D:\llama-omni-models\runtime'
$models='D:\llama-omni-models\MiniCPM-o-5_5-gguf'
if ((Get-ChildItem $models -Filter '*.gguf' -File -Recurse).Count -ne 10) {throw 'Waiting for the ten GGUF files.'}
if (Get-NetTCPConnection -State Listen -LocalPort 19095 -ErrorAction SilentlyContinue) {throw 'Port 19095 already in use.'}
Start-Process wsl.exe -ArgumentList '-d Ubuntu --cd ~ --exec bash minicpm55/launch.sh' -WindowStyle Hidden -RedirectStandardOutput "$runtime\startup.log" -RedirectStandardError "$runtime\startup-error.log"
