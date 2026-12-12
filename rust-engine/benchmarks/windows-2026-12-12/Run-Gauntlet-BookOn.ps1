[CmdletBinding()]
param([ValidateRange(2,10000)][int]$GamesPerOpponent=200,[ValidateRange(1,6)][int]$Concurrency=6,[switch]$Smoke)
$ErrorActionPreference='Stop'
$root=$PSScriptRoot
$base=Split-Path -Parent $root
if($GamesPerOpponent % 2){throw 'Use an even number of games per opponent.'}
if($Smoke){$GamesPerOpponent=2; $Concurrency=2}
$cli=Join-Path $base 'Cute Chess\cutechess-1.5.1-win64\cutechess-cli.exe'
$engine=Join-Path $base 'source\rust-engine\target\release\kieran-chess.exe'
$cfg=Join-Path $base 'match-config.json'
if($true){$engine=Join-Path $root 'Candidate-afe81d7\kieran-chess.exe';$cfg=Join-Path $root 'Candidate-afe81d7\match-book-on.json'}
$ordo=Join-Path $root 'tools\Ordo\ordo-1.0-win\ordo-win64.exe'
$roster=Get-Content -LiteralPath (Join-Path $root 'roster.json') -Raw | ConvertFrom-Json
$book=Join-Path $root $roster.openings
$format=[IO.Path]::GetExtension($book).TrimStart('.').ToLower()
if($format -notin 'pgn','epd'){throw 'Use an EPD or PGN opening suite.'}
foreach($f in $cli,$engine,$cfg,$ordo,$book){if(!(Test-Path -LiteralPath $f -PathType Leaf)){throw "Missing file: $f"}}
foreach($op in $roster.opponents){
 $exe=[IO.Path]::GetFullPath((Join-Path $root $op.exe))
 if(!(Test-Path -LiteralPath $exe -PathType Leaf)){throw "Missing executable for $($op.name): $exe"}
 if($op.id -notmatch '^[a-z0-9-]+$'){throw 'Invalid opponent ID.'}
}
if(($roster.opponents | Where-Object {$null -ne $_.ccrl}).Count -lt 4){throw 'At least four published CCRL anchors are required.'}
try{$guard=[IO.File]::Open((Join-Path $root 'gauntlet.lock'),[IO.FileMode]::OpenOrCreate,[IO.FileAccess]::ReadWrite,[IO.FileShare]::None)}catch{throw 'Another gauntlet is running.'}
$runId=(Get-Date -Format 'yyyyMMdd-HHmmss')+'-'+[guid]::NewGuid().ToString('N').Substring(0,6)
$run=Join-Path $root ('runs\'+$(if($Smoke){'book-on-smoke-'}else{'book-on-'})+$runId)
New-Item -ItemType Directory -Path $run | Out-Null
$log=Join-Path $run 'match.log'; $out=Join-Path $run 'games.pgn'; $anchors=Join-Path $run 'anchors.csv'; $state=Join-Path $run 'state.json'
$done=0;$timeLosses=0
function Write-RunState([string]$status,[string]$opponent,[string]$errorMessage=''){
  [ordered]@{Status=$status;RunnerPID=$PID;Run=$run;Smoke=[bool]$Smoke;Completed=$done;Expected=$GamesPerOpponent*$roster.opponents.Count;Opponent=$opponent;TimeForfeits=$timeLosses;UpdatedUtc=[datetime]::UtcNow.ToString('o');Error=$errorMessage} |
   ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $state -Encoding utf8NoBOM
}
try {
 $manifest=[ordered]@{Candidate='Kieran Rust afe81d7';Build='afe81d7ff6185da2e19a34af5efc51539d37ed51';Clock='10+0.1';Concurrency=$Concurrency;GamesPerOpponent=$GamesPerOpponent;EngineBook='book-gauntlet-extensions.json';Anchors=$roster;Inputs=@(Get-FileHash -LiteralPath @($engine,$cfg,$book,$cli,$ordo,(Join-Path (Split-Path -Parent $engine) 'opening\book-gauntlet-extensions.json')) | Select-Object Path,Hash)}
 $manifest | ConvertTo-Json -Depth 9 | Set-Content -LiteralPath (Join-Path $run 'manifest.json') -Encoding utf8NoBOM
 $roster.opponents | Where-Object {$null -ne $_.ccrl} | ForEach-Object {'"'+$_.name+'",'+$_.ccrl} | Set-Content -LiteralPath $anchors -Encoding utf8NoBOM
 if(!$Smoke){Set-Content -LiteralPath (Join-Path $root 'Latest Book-On Run.txt') -Value $run -Encoding utf8NoBOM}
 Write-RunState 'Running' ''
 Write-Host "Gauntlet output: $run"
 foreach($op in $roster.opponents){
  Write-RunState 'Running' $op.name
  $exe=[IO.Path]::GetFullPath((Join-Path $root $op.exe))
  $outOne=Join-Path $run ($op.id+'.pgn');$oneLog=Join-Path $run ($op.id+'.log')
  [string[]]$argv=@('-engine','name=Kieran Rust afe81d7',"cmd=$engine",('dir='+(Split-Path -Parent $engine)),'arg=--config',"arg=$cfg",
       '-engine',"name=$($op.name)","cmd=$exe",('dir='+(Split-Path -Parent $exe)))
  foreach($opt in @($op.options)){if($opt){$argv+="option.$opt"}}
  $argv+=@('-each','proto=uci','tc=10+0.1','-games','2','-rounds',[string]($GamesPerOpponent/2),
       '-repeat','-concurrency',[string]$Concurrency,'-openings',"file=$book","format=$format",'order=sequential','-pgnout',$outOne,'fi')
  & $cli @argv 2>&1 | Tee-Object -FilePath $oneLog | Tee-Object -FilePath $log -Append
  $code=$LASTEXITCODE
  if($code -ne 0){throw "Cute Chess stopped with exit $code for $($op.name); see $oneLog"}
  $pgnText=Get-Content -LiteralPath $outOne -Raw
  $count=[regex]::Matches($pgnText,'(?m)^\[Result "(1-0|0-1|1/2-1/2)"\]').Count
  $logText=Get-Content -LiteralPath $oneLog -Raw
  if($logText -match '(?i)illegal move|disconnect|crash|stalled|failed to start|invalid (?:option|move)|not a valid |connection stalls'){throw "Engine or protocol failure for $($op.name); see $oneLog"}
  if($count -ne $GamesPerOpponent){throw "Expected $GamesPerOpponent results for $($op.name); found $count"}
  $timeLosses+=[regex]::Matches($logText,'(?im)^Finished game.*(?:loses on time|time forfeit|wins on time)').Count
  if($Smoke -and $timeLosses){throw 'Pilot reported a time forfeit. Inspect logs before starting the full run.'}
  [IO.File]::AppendAllText($out,$pgnText+[Environment]::NewLine+[Environment]::NewLine,[Text.UTF8Encoding]::new($false))
  $done+=$count
 }
 if(!$Smoke){
   $ratings=Join-Path $run 'ratings.txt'
   & $ordo -q -p $out -m $anchors -W -D -s 3000 -n 2 -F 95 -o $ratings -c (Join-Path $run 'ratings.csv') -j (Join-Path $run 'head-to-head.txt') 2>&1 | Tee-Object -FilePath (Join-Path $run 'ordo.log')
   if($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath $ratings)){throw 'Ordo did not produce ratings; see ordo.log.'}
   Get-Content -LiteralPath $ratings
 }
 Write-RunState 'Complete' ''
} catch {
 Write-RunState 'Failed' '' $_.Exception.Message
 throw
} finally {$guard.Dispose()}






