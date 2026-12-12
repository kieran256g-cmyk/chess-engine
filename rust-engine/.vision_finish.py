import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import chess.pgn
load=lambda p:json.loads(Path(p).read_text())
raw=load("vision-results/position-results.json")
probe=load("vision-probe-results/position-results.json")
get=lambda p,k:load(Path(p)/f"{k}.json")["summary"]
games={k:get("vision-results",k) for k in ("vision-lite","vision-deep")}
games["vision-probe"]=get("vision-probe-results","vision-probe")
winning=games["vision-probe"].get("win",0)>games["vision-probe"].get("loss",0)
discussion=(
    "The targeted profile also won more games than it lost in the small equal-time sample. "
    "It is the preferred new profile, not a general Elo claim."
    if winning else
    "The targeted profile repaired important tactical test positions, but the equal-clock test did not demonstrate a stronger general-purpose default. It remains an opt-in analysis profile."
)
if winning:
    Path("config.json").write_bytes(Path("vision-probe.json").read_bytes())
preferred="vision-probe" if winning else "postbook-control"
tab=[]
for name,data in games.items():
    src=probe if name=="vision-probe" else raw
    tab.append(f"| {name} | {src['summary']['historical'][name]['two_point_errors']} | {src['summary']['fresh'][name]['mean_gap']/100:.2f} | {data.get('win',0)}–{data.get('draw',0)}–{data.get('loss',0)} | {data.get('unfinished',0)} |")
for folder,name in [("vision-results","vision-lite"),("vision-results","vision-deep"),("vision-probe-results","vision-probe")]:
    with (Path(folder)/f"{name}.pgn").open() as f:
        count=0
        while (g:=chess.pgn.read_game(f)):
            assert not g.errors
            count+=1
        assert count==24
q=next(r for r in probe["positions"] if r["case"]=="level 6, white, move 9")
w=q["profiles"]
assert w["control"]["san"]=="Qd2" and w["vision-probe"]["san"]=="Bd2"
assert w["vision-probe"]["cp"]>w["control"]["cp"]
doc=f"""# Tactical vision: quiet threats after book

The engine now recognises quiet bishop, rook, and queen replies that line up against the king or queen through a single defender. When a risky move is about to become the best move, the optional tactical profiles re-search it 1–2 plies deeper. They do not cut other legal moves.

- `vision-lite.json`: extra verification with the existing ranker, without extra checks at the horizon.
- `vision-deep.json`: deeper verification and at most two quiet checks at the first quiescence frontier.
- `vision-probe.json`: the deeper profile but pays for extra horizon checks only inside the verification search.
- `postbook-control.json`: the prior aggressive expanded-book profile.

All profiles use the same selected evaluator and opening book. No Stockfish executable is needed for play. Every profile still scores mate highest and drawn positions zero.

In the observed `9.Qd2` example, the targeted profile switched to **9.Bd2**. Stockfish 19 graded the two moves at **{w['control']['cp']/100:.2f}** and **{w['vision-probe']['cp']/100:.2f}**, from White's point of view.

| Profile | Errors ≥2 eval points on 6 old losses | Mean gap on 24 unseen positions* | Timed wins–draws–losses | Unfinished |
|---|---:|---:|---:|---:|
{chr(10).join(tab)}

*Versus Stockfish's best compared move, at equal requested depth 4, with selective verification where enabled. Control: three large errors on the six old losses, six on the 24 fresh positions, mean gap 1.00. These are move-quality checks, not full-game strength. The timed matches begin from colour-swapped fresh positions after the opening, with a 55 ms move budget on both sides, and separate starting seeds for the final probe.

{discussion}

A separate fixed-time position replay used 55 ms per move. On the 24 fresh positions, control made three ≥2-point errors and the targeted profile made five. In the six old losses, control made one and the targeted profile made zero. Both selected Bd2 on the Qd2 position at this time budget. The fixed-depth improvement is real on the replay but does not establish a fast-play upgrade.

Preferred `config.json`: **{preferred}**.

To try the targeted preset from the engine directory:

```text
cargo run --release --locked -- --config vision-probe.json --play
```

The report includes the unaltered match results and replays. To rerun, use `tools/test_vision.py` with a release engine and Stockfish 19. No Windows build is included.
"""
Path('TACTICAL-VISION.md').write_text(doc)
base=['Cargo.lock','Cargo.toml','README.md','RESULTS.md','SELFPLAY.md','TACTICS.md','TEACHER-TRAINING.md','OPENING-BOOK.md','TACTICAL-VISION.md','config.json','tactics.json','tactics-order-only.json','deep-tactics.json','opening.json','aggressive-opening.json','opening-expanded.json','aggressive-opening-expanded.json','postbook-control.json','vision-lite.json','vision-deep.json','vision-probe.json','requirements-train.txt','.gitignore']
files=[Path(n) for n in base]
for folder in ['src','model','tools','opening','opening-results','opening-expanded-results','benchmark','tactics-results','teacher-results','vision-results','vision-probe-results']:
 files.extend(p for p in Path(folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and not p.name.startswith('internal-'))
files += [Path('selfplay/round1-games.json.gz')]+[p for p in Path('selfplay/run').glob('*') if p.is_file() and not p.name.endswith('-config.json') and p.name not in ('final-champion.json','round-01-training.json.gz')]
target=Path('../../kieran-chess-tactical-vision.zip')
with ZipFile(target,'w',ZIP_DEFLATED) as z:
 for f in sorted(files):z.write(f,"kieran-chess-tactical-vision/rust-engine/"+f.as_posix())
 for f in sorted(Path('../../.runtime/baseline').glob('*.py')):
  z.write(f,"kieran-chess-tactical-vision/baseline-python/"+f.name)
 z.write('../requirements.txt','kieran-chess-tactical-vision/baseline-python/requirements.txt')
with ZipFile(target) as z: assert z.testzip() is None
print(games,preferred,len(files)+4,target.stat().st_size)
