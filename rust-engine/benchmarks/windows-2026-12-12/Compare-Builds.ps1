[CmdletBinding()]
param(
 [string]$BaselineExe=(Join-Path $PSScriptRoot 'Baseline-f6cd6c4\rust-engine\target\release\kieran-chess.exe'),
 [string]$BaselineConfig=(Join-Path $PSScriptRoot 'Baseline-f6cd6c4\rust-engine\sprt-config.json'),
 [string]$Openings=(Join-Path $PSScriptRoot 'tools\Opening suite\8moves_v3.pgn'),
 [string]$CandidateExe=(Join-Path (Split-Path -Parent $PSScriptRoot) 'source\rust-engine\target\release\kieran-chess.exe'),
 [string]$CandidateConfig=(Join-Path (Split-Path -Parent $PSScriptRoot) 'match-config.json'),
 [ValidateRange(1,6)][int]$Concurrency=6,
 [ValidateRange(2,1000000)][int]$MaxGames=30000
)
$ErrorActionPreference='Stop'
if($MaxGames % 2){throw 'MaxGames must be even to pair colours.'}
function Resolve-File([string]$p){
 if(!(Test-Path -LiteralPath $p -PathType Leaf)){throw "Missing file: $p"}
 (Resolve-Path -LiteralPath $p).ProviderPath
}
$cli=Resolve-File (Join-Path (Split-Path -Parent $PSScriptRoot) 'Cute Chess\cutechess-1.5.1-win64\cutechess-cli.exe')
$ce=Resolve-File $CandidateExe; $cc=Resolve-File $CandidateConfig
$be=Resolve-File $BaselineExe; $bc=Resolve-File $BaselineConfig
$suite=Resolve-File $Openings
$fmt=[IO.Path]::GetExtension($suite).TrimStart('.').ToLowerInvariant()
if($fmt -notin 'epd','pgn'){throw 'Openings must be EPD or PGN.'}
if(($ce -eq $be) -and ($cc -eq $bc)){throw 'The two builds must not be identical.'}
$id=(Get-Date -Format 'yyyyMMdd-HHmmss')+'-'+[guid]::NewGuid().ToString('N').Substring(0,6)
$run=Join-Path $PSScriptRoot ('runs\sprt-'+$id)
New-Item -ItemType Directory -Path $run | Out-Null
$pgn=Join-Path $run 'games.pgn'; $log=Join-Path $run 'match.log'
[string[]]$argv=@(
 '-engine','name=Candidate',"cmd=$ce",('dir='+(Split-Path -Parent $ce)),'arg=--config',"arg=$cc",
 '-engine','name=Baseline',"cmd=$be",('dir='+(Split-Path -Parent $be)),'arg=--config',"arg=$bc",
 '-each','proto=uci','tc=10+0.1','-games','2','-rounds',[string]($MaxGames/2),'-repeat',
 '-openings',"file=$suite","format=$fmt",'order=random','-srand','739225',
 '-concurrency',[string]$Concurrency,'-sprt','elo0=0','elo1=5','alpha=0.05','beta=0.05',
 '-pgnout',$pgn,'fi'
)
[ordered]@{CandidateExe=$ce;CandidateConfig=$cc;BaselineExe=$be;BaselineConfig=$bc;Openings=$suite;Arguments=$argv;
 SHA256=@(Get-FileHash -LiteralPath @($ce,$cc,$be,$bc,$suite) | Select-Object Path,Hash)} | ConvertTo-Json -Depth 6 |
 Set-Content -LiteralPath (Join-Path $run 'manifest.json') -Encoding utf8NoBOM
Write-Host "SPRT output: $run"
& $cli @argv 2>&1 | Tee-Object -FilePath $log
if($LASTEXITCODE -ne 0){throw "Cute Chess stopped with exit $LASTEXITCODE."}
if((Get-Content -LiteralPath $log -Raw) -match '(?i)illegal move|disconnect|crash|stalled|failed to start'){throw 'Engine failure: results are not suitable for strength measurement.'}

