# Download nihui/h3-ncnn-vulkan onto the Windows Vulkan GPU box (Arc Pro B70).
# Run in PowerShell as a normal user. Models are large — download is separate.
#
#   powershell -ExecutionPolicy Bypass -File setup_h3_ncnn_windows.ps1
#   powershell -ExecutionPolicy Bypass -File setup_h3_ncnn_windows.ps1 -InstallDir D:\h3-ncnn-vulkan

param(
    [string]$InstallDir = "$env:USERPROFILE\h3-ncnn-vulkan",
    [string]$ReleaseTag = "20261127",
    [switch]$SkipGatewayCopy
)

$ErrorActionPreference = "Stop"
$zipName = "h3-ncnn-vulkan-$ReleaseTag-windows.zip"
$url = "https://github.com/nihui/h3-ncnn-vulkan/releases/download/$ReleaseTag/$zipName"
$zipPath = Join-Path $env:TEMP $zipName

Write-Host "Install dir: $InstallDir"
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null

Write-Host "Downloading $url ..."
Invoke-WebRequest -Uri $url -OutFile $zipPath
Write-Host "Extracting..."
Expand-Archive -Path $zipPath -DestinationPath $InstallDir -Force

$exe = Get-ChildItem -Path $InstallDir -Recurse -Filter "h3-ncnn-vulkan.exe" | Select-Object -First 1
if (-not $exe) { throw "h3-ncnn-vulkan.exe not found after extract" }
Write-Host "Binary: $($exe.FullName)"

$modelDir = Join-Path $exe.DirectoryName "models\h3"
New-Item -ItemType Directory -Force -Path $modelDir | Out-Null

# Copy gateway next to the binary if this script lives in a SceneMux checkout
$gatewaySrc = Join-Path $PSScriptRoot "h3_ncnn_gateway.py"
if ((Test-Path $gatewaySrc) -and -not $SkipGatewayCopy) {
    Copy-Item $gatewaySrc (Join-Path $exe.DirectoryName "h3_ncnn_gateway.py") -Force
    Write-Host "Copied h3_ncnn_gateway.py next to the binary"
}

Write-Host ""
Write-Host "NEXT — download models (large) into: $modelDir"
Write-Host "  pip install -U huggingface_hub"
Write-Host "  hf download nihui-szyl/h3-ncnn --local-dir `"$($exe.DirectoryName)\models`" --include `"h3/*`""
Write-Host "  # Or a smaller T2VA-first set; see https://github.com/nihui/h3-ncnn-vulkan#prepare-model-files"
Write-Host ""
Write-Host "START gateway (leave this window open):"
Write-Host "  `$env:H3_NCNN_BINARY = `"$($exe.FullName)`""
Write-Host "  `$env:H3_NCNN_MODEL_DIR = `"$modelDir`""
Write-Host "  `$env:H3_WEIGHT_TMPDIR = `"$env:TEMP\h3-weight-stream`""
Write-Host "  python `"$(Join-Path $exe.DirectoryName 'h3_ncnn_gateway.py')`" --listen 0.0.0.0 --port 8199"
Write-Host ""
Write-Host "Allow TCP 8199 in Windows Firewall for the LAN."
Write-Host "On the SceneMux API host set:"
Write-Host "  H3_NCNN_REMOTE_URL=http://192.168.4.23:8199"
Write-Host "  # then pick preset Vulkan H3 in the studio"
