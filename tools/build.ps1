[CmdletBinding()]
param(
    [switch]$Native,
    [switch]$NoLadspa,
    [switch]$DebugBuild
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$cmake = Get-Command cmake.exe -ErrorAction SilentlyContinue
if ($cmake) {
    $bin = Split-Path -Parent $cmake.Source
} else {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (-not (Test-Path -LiteralPath $vswhere)) { throw 'Install Visual Studio Build Tools with C++ and CMake.' }
    $vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vs) { throw 'Visual Studio C++ tools were not found.' }
    $bin = Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin'
}
$cmakeExe = Join-Path $bin 'cmake.exe'
$ctestExe = Join-Path $bin 'ctest.exe'
$build = Join-Path $root 'build'
$prefix = Join-Path $root 'dist\windows-x64'
$config = 'Release'
$runtime = 'MultiThreaded'
if ($DebugBuild) {
    $config = 'Debug'
    $runtime = 'MultiThreadedDebug'
    $prefix += '-debug'
}
& $cmakeExe -S $root -B $build -A x64 "-DDF_NATIVE=$($Native.IsPresent)" "-DDF_BUILD_LADSPA=$(-not $NoLadspa.IsPresent)" "-DCMAKE_MSVC_RUNTIME_LIBRARY=$runtime" -DBUILD_TESTING=ON -DDF_BUILD_SHARED=ON
if ($LASTEXITCODE) { throw 'Configuration failed.' }
& $cmakeExe --build $build --config $config -- /m:1 /nodeReuse:false
if ($LASTEXITCODE) { throw 'Compilation failed.' }
& $ctestExe --test-dir $build -C $config --output-on-failure
if ($LASTEXITCODE) { throw 'Tests failed.' }
& $cmakeExe --install $build --config $config --prefix $prefix
if ($LASTEXITCODE) { throw 'Installation failed.' }
Write-Host "Ready: $prefix\bin\deep-filter.exe"
