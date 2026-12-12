import json
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import chess.pgn
def get(p):return json.loads(Path(p).read_text())
old=get("score-cache-results/fixed-depth.json")["summary"]
fast=get("compact-cache-results/fixed-depth.json")["summary"]
fit=get("activity-results/training.json")
sets=[
 ("Score cache, first version","score-cache-results","score-cache"),
 ("Compact cache","compact-cache-results","score-cache-compact"),
 ("Piece activity vs cache-only","activity-results","score-cache-activity"),
 ("Activity and mating nets vs cache-only","activity-results","score-cache-mating-nets"),
 ("Compact cache + existing tactical eval","cache-threat-results","score-cache-compact-threat"),
 ("Compact cache + activity","cache-activity-confirmation","score-cache-compact-activity"),
 ("Compact cache + activity and mating nets","cache-activity-confirmation","score-cache-compact-mating-nets")]
rows=[];trials={}
for human,folder,profile in sets:
    file=Path(folder)/f"{profile}.json"
    v=get(file)["summary"];trials[profile]=v
    with file.with_suffix(".pgn").open() as f:
        n=0
        while (game:=chess.pgn.read_game(f)):
            assert not game.errors
            n+=1
        assert n==sum(v.values())==24,(profile,n,v)
    rows.append(f"| {human} | {v.get('win',0)} | {v.get('draw',0)} | {v.get('loss',0)} | {v.get('unfinished',0)} |")
cfg=get("config.json")
assert cfg["aggressive"] and cfg["opening_book"] and not cfg.get("score_cache",False)
doc=f"""# Search-score cache, piece activity, and mating nets

## Search reuse

The old table stores move hints. The optional new one also stores an exact score or an alpha–beta bound when the compared tree was searched without late reductions. It checks the same board, requested depth, distance from root, half-move clock, reversible repetition signature, and search mode. It does not treat a shallow or reduced result as a proven deeper one. It distinguishes normal search from quiescence. Cache entries stay inside the search for the current move.

The first implementation saved nodes but ran slower. The compact profile uses a smaller table, skips cheap quiet nodes, and avoids caching stand-pat cutoffs. Strict search found the same score with the cache on and off on {fast['strict_equal_score_count']} positions. At depth 6 over {fast['test_positions']} positions, the compact cache used **{100*(1-fast['median_node_ratio']):.1f}% fewer median nodes** and **{100*(1-fast['median_wall_ratio']):.1f}% less median wall time** on the test system. This is a speed result, not an Elo increase.

## Evaluation

The same kind of piece can be worth more in an active position. The optional activity head scores usable squares and trapped pieces by piece type; it is added to, not substituted for, the existing position evaluator. The mating-net head learns from attackers working together, double-covered flight squares, and supported checks. A static net is only pressure: search still has to prove mate, and a drawn terminal position still scores zero.

On {fit['fresh_pairs']} unseen tactical pairs, agreement with the teacher rose from **{100*fit['base']['pair_accuracy']:.1f}%** to **{100*fit['activity-head']['pair_accuracy']:.1f}%** with activity and **{100*fit['activity-net-head']['pair_accuracy']:.1f}%** with activity plus nets. This measures static preferences, not full-game performance.

## Matched games at 55 ms

The book is disabled only in these checks, which start from the same post-opening positions with colours swapped. Play presets retain the aggressive expanded book. The first activity and net trials compare against the first cache, while the compact combinations compare against the regular aggressive profile. The tactical retest compares against the compact cache without the tactical head.

| Tested profile | Wins | Draws | Losses | Unfinished |
|---|---:|---:|---:|---:|
{chr(10).join(rows)}

A small speed gain and stronger results on some positions did not justify replacing the default fast-play preset. The new options are available individually:

- `score-cache-compact.json` for the lower-overhead cache.
- `score-cache-compact-activity.json` for the compact cache plus active-piece evaluation.
- `score-cache-compact-mating-nets.json` for those features plus mating-net pressure.

For example, from `rust-engine`:
```text
cargo run --release --locked -- --config score-cache-compact-mating-nets.json --play
```

The package includes Rust source, learned weights, reports and PGNs. No Windows executable is included.
"""
Path("CACHE-ACTIVITY-NETS.md").write_text(doc)
base=['Cargo.lock','Cargo.toml','README.md','RESULTS.md','SELFPLAY.md','TACTICS.md','TEACHER-TRAINING.md','OPENING-BOOK.md','TACTICAL-VISION.md','TACTICAL-EVALUATOR.md','CACHE-ACTIVITY-NETS.md','config.json','tactics.json','tactics-order-only.json','deep-tactics.json','opening.json','aggressive-opening.json','opening-expanded.json','aggressive-opening-expanded.json','postbook-control.json','vision-lite.json','vision-deep.json','vision-probe.json','threat-eval.json','threat-eval-probe.json','requirements-train.txt','.gitignore','cache-control.json','score-cache.json','score-cache-compact.json','score-cache-activity.json','score-cache-mating-nets.json','score-cache-compact-activity.json','score-cache-compact-mating-nets.json','score-cache-compact-threat.json']
files=[Path(n) for n in base]
for folder in ['src','model','tools','opening','opening-results','opening-expanded-results','benchmark','tactics-results','teacher-results','vision-results','vision-probe-results','threat-eval-results','threat-eval-probe-results','score-cache-results','compact-cache-results','activity-results','cache-threat-results','cache-activity-confirmation']:
 files.extend(p for p in Path(folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and not p.name.startswith('internal-'))
files += [Path('selfplay/round1-games.json.gz')]+[p for p in Path('selfplay/run').glob('*') if p.is_file() and not p.name.endswith('-config.json') and p.name not in ('final-champion.json','round-01-training.json.gz')]
out=Path('../../kieran-chess-cache-activity-nets.zip')
with ZipFile(out,'w',ZIP_DEFLATED) as z:
 for f in sorted(files):z.write(f,"kieran-chess-cache-activity-nets/rust-engine/"+f.as_posix())
 for f in sorted(Path('../../.runtime/baseline').glob('*.py')):
  z.write(f,"kieran-chess-cache-activity-nets/baseline-python/"+f.name)
 z.write('../requirements.txt','kieran-chess-cache-activity-nets/baseline-python/requirements.txt')
with ZipFile(out) as z:assert z.testzip() is None
print('verified',len(files)+4,out.stat().st_size)
print(trials)
