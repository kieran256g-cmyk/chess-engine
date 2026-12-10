"""Compare two UCI binaries at the same depth, alternating order."""
import argparse
import json
import random
import statistics
import time
from pathlib import Path

import chess
import chess.engine
from teacher_data import load

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("output", type=Path)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--pvs", action="store_true")
    p.add_argument("--strict", action="store_true", help="Disable late-move reductions")
    p.add_argument("--short", action="store_true", help="Six positions for quick ablation")
    args = p.parse_args()
    rows = load(ROOT / "accuracy-results/fresh-sound-final.json.gz")["rows"]
    rng = random.Random(11606023)
    rng.shuffle(rows)
    boards = [chess.Board(r["fen"]) for r in rows]
    boards = [b for b in boards if not b.is_game_over(claim_draw=True)
              and b.legal_moves.count() >= 9][:(6 if args.short else 32)]
    boards += [] if args.short else [chess.Board(f) for f in [
        "r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1",
        "r3k2r/8/8/8/3Pp3/8/8/R3K2R b KQkq d3 0 1",
        "8/1P4k1/8/8/8/8/6p1/1K6 w - - 0 1",
        "8/8/8/8/4K3/7k/Q7/8 w - - 0 1",
    ]]
    cfg = {"position_model": str(ROOT / "model/teacher-quiet.json"),
           "value_head": str(ROOT / "model/neural-value-sound.json"), "aggressive": True}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.strict:
        cfg["late_move_reduction"] = False
    engines = []
    for i, binary in enumerate((args.before,args.after)):
        path = args.output.with_suffix(f".config-{i}.json")
        current = dict(cfg)
        if args.pvs and i == 1:
            current["pvs"] = True
        path.write_text(json.dumps(current))
        engines.append(chess.engine.SimpleEngine.popen_uci(
            [str(Path(binary).resolve()), "--config", str(path.resolve())]))
    results = []
    try:
        for i, b in enumerate(boards):
            entries = [None, None]
            for j in (range(2) if i % 2 == 0 else reversed(range(2))):
                t = time.perf_counter()
                result = engines[j].play(b, chess.engine.Limit(depth=args.depth),
                                         game=object(), info=chess.engine.INFO_ALL)
                entries[j] = dict(ms=1000*(time.perf_counter() - t), move=result.move.uci(),
                                  nodes=result.info["nodes"], score=str(result.info["score"].relative))
            a, c = entries
            required = ("score", "nodes", "move") if not args.pvs else (("score",) if args.strict else ())
            for k in required:
                assert a[k] == c[k], (b.fen(), k, a, c)
            results.append(dict(fen=b.fen(), before=a, after=c))
    finally:
        for e in engines:
            e.quit()
    ratios = [r["after"]["ms"] / r["before"]["ms"] for r in results if r["before"]["ms"] >= 4]
    def times(which):
        ws=sorted(r[which]["ms"] for r in results)
        return {"median_ms": statistics.median(ws), "p90_ms": ws[(9*len(ws)+9)//10 - 1]}
    summary = dict(before=times("before"), after=times("after"), depth=args.depth, positions=len(results), measured=len(ratios),
                   equal=sum(all(r["before"][k]==r["after"][k] for k in ("nodes","score","move")) for r in results),
                   equal_scores=sum(r["before"]["score"]==r["after"]["score"] for r in results),
                   median_node_ratio=statistics.median(r["after"]["nodes"]/r["before"]["nodes"] for r in results),
                   median_wall_ratio=statistics.median(ratios),
                   total_wall_ratio=sum(r["after"]["ms"] for r in results) /
                                    sum(r["before"]["ms"] for r in results))
    args.output.write_text(json.dumps(dict(summary=summary, positions=results), indent=2)+"\n")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
