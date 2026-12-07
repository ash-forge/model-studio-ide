param(
    [string]$Version = "2.0.0",
    [string]$Runtime = "win-x64",
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$appProj = Join-Path $root "ModelStudio.App\ModelStudio.App.csproj"
$publishDir = Join-Path $root "publish\$Runtime"
$distDir = Join-Path $root "dist"

New-Item -ItemType Directory -Force -Path $distDir | Out-Null

if (-not $SkipTests) {
    Write-Host "[1/4] Building & Running ModelStudio.Tests (Release)..." -ForegroundColor Cyan
    dotnet build (Join-Path $root "ModelStudioIDE.csproj") -c Release
    if ($LASTEXITCODE -ne 0) { throw "dotnet build failed with exit code $LASTEXITCODE" }
    dotnet test (Join-Path $root "ModelStudio.Tests\ModelStudio.Tests.csproj") -c Release
    if ($LASTEXITCODE -ne 0) { throw "dotnet test failed with exit code $LASTEXITCODE" }
}

Write-Host "[2/4] Publishing self-contained single-file WPF IDE ($Runtime) v$Version..." -ForegroundColor Cyan
if (Test-Path $publishDir) { Remove-Item $publishDir -Recurse -Force }
dotnet publish $appProj -c Release -r $Runtime --self-contained true `
    -p:Version=$Version `
    -p:PublishSingleFile=true `
    -p:IncludeNativeLibrariesForSelfExtract=true `
    -p:EnableCompressionInSingleFile=true `
    -p:DebugType=none `
    -p:DebugSymbols=false `
    -o $publishDir
if ($LASTEXITCODE -ne 0) { throw "dotnet publish failed with exit code $LASTEXITCODE" }

$exePath = Join-Path $publishDir "ModelStudio.App.exe"
if (-not (Test-Path $exePath)) { throw "Published executable missing: $exePath" }

Write-Host "[3/4] Packaging portable executable & archive..." -ForegroundColor Cyan
$portableExe = Join-Path $distDir "ModelStudio-IDE-v$Version-$Runtime-Portable.exe"
$portableZip = Join-Path $distDir "ModelStudio-IDE-v$Version-$Runtime-Portable.zip"
Copy-Item $exePath $portableExe -Force

$staging = Join-Path $env:TEMP "mside_stage_$Version"
if (Test-Path $staging) { Remove-Item $staging -Recurse -Force }
New-Item -ItemType Directory -Force -Path $staging | Out-Null
Copy-Item $exePath (Join-Path $staging "ModelStudio.App.exe")
Copy-Item (Join-Path $root "README.md") (Join-Path $staging "README.md")
Copy-Item (Join-Path $root "LICENSE") (Join-Path $staging "LICENSE")
if (Test-Path $portableZip) { Remove-Item $portableZip -Force }
Compress-Archive -Path "$staging\*" -DestinationPath $portableZip -CompressionLevel Optimal
Remove-Item $staging -Recurse -Force

Write-Host "[4/4] Compiling Inno Setup 6 Windows Installer..." -ForegroundColor Cyan
$isccCandidates = @(
    (Get-Command iscc -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source),
    "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
    "C:\Program Files\Inno Setup 6\ISCC.exe",
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
) | Where-Object { $_ -and (Test-Path $_) }

$iscc = $isccCandidates | Select-Object -First 1
if (-not $iscc) { throw "Inno Setup 6 (ISCC.exe) not found." }

& $iscc "/DAppVersion=$Version" (Join-Path $root "installer\ModelStudioIDE.iss")
if ($LASTEXITCODE -ne 0) { throw "ISCC failed with exit code $LASTEXITCODE" }

$setupExe = Join-Path $distDir "ModelStudio-IDE-v$Version-$Runtime-Setup.exe"
$assets = @($setupExe, $portableExe, $portableZip) | Where-Object { Test-Path $_ }
$checksumFile = Join-Path $distDir "SHA256SUMS.txt"
$lines = foreach ($file in $assets) {
    $hash = (Get-FileHash -Path $file -Algorithm SHA256).Hash.ToLowerInvariant()
    "$hash  $(Split-Path -Leaf $file)"
}
Set-Content -Path $checksumFile -Value $lines -Encoding ASCII

Write-Host "`nRelease artifacts ready in $distDir :" -ForegroundColor Green
Get-ChildItem $distDir | Select-Object Name, @{N='SizeMB';E={[math]::Round($_.Length / 1MB, 2)}} | Format-Table -AutoSize
