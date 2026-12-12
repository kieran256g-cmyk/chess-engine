# Build for the CPU in this computer, without overwriting the portable build.
$ErrorActionPreference = 'Stop'
$previousFlags = $env:RUSTFLAGS
Push-Location $PSScriptRoot
try {
    $env:RUSTFLAGS = ("$previousFlags -C target-cpu=native").Trim()
    cargo build --release --target-dir target-native
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Host 'Built target-native/release/kieran-chess.exe for this CPU.'
} finally {
    $env:RUSTFLAGS = $previousFlags
    Pop-Location
}
