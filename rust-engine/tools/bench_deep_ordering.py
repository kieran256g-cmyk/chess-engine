"""Compare optional quiet cutoff ordering on frozen sound-play holdout."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import time

import chess
import chess.engine
import numpy as np

from teacher_data import load

ROOT = Path(__file__).resolve().parents[1]


def evaluate(job):
    binary, sf, profiles, depth, strict, rows = job
    out = []
    with ExitStack() as stack:
        engines = [stack.enter_context(chess.engine.SimpleEngine.popen_uci([binary, "--config", path])) for path in profiles]
        fish = stack.enter_context(chess.engine.SimpleEngine.popen_uci(sf)) if not strict else None
        if fish:
            fish.configure({"Hash": 20, "Threads": 1})
        for i, row in rows:
            b = chess.Board(row["fen"])
            result = {}
            for k in (i % 2, 1 - i % 2):
                start = time.perf_counter()
                r = engines[k].play(b, chess.engine.Limit(depth=depth), game=object(),
                                    info=chess.engine.INFO_ALL)
                assert r.move in b.legal_moves
                result[k] = {"move": r.move.uci(), "nodes": r.info["nodes"], "score":
                             r.info["score"].relative.score(mate_score=30_000),
                             "ms": round((time.perf_counter() - start) * 1000, 2)}
            if strict:
                assert result[0]["score"] == result[1]["score"], (row, result)
            else:
                chosen = {chess.Move.from_uci(r["move"]) for r in result.values()}
                best = fish.analyse(b, chess.engine.Limit(nodes=40000), game=object())["pv"][0]
                chosen.add(best)
                refs = {
                    m.uci(): fish.analyse(b, chess.engine.Limit(nodes=30000),
                                           root_moves=[m], game=object())["score"].relative.score(mate_score=1400)
                    for m in sorted(chosen, key=lambda x: x.uci())
                }
                target = max(refs.values())
                for r in result.values():
                    r["loss_cp"] = max(0, target - refs[r["move"]])
            out.append({"fen": row["fen"], "before": result[0], "after": result[1]})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("stockfish", type=Path)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--depth", type=int, default=7)
    p.add_argument("--positions", type=int, default=40)
    p.add_argument("--strict", action="store_true")
    p.add_argument("--mode", choices=("both", "order", "probe"), default="both")
    a = p.parse_args()
    pool = load(ROOT / "accuracy-results/fresh-sound-final.json.gz")["rows"]
    rng = random.Random(27104803)
    rng.shuffle(pool)
    rows, seen = [], set()
    for r in pool:
        b = chess.Board(r["fen"])
        if (r["game"] not in seen and abs(r["cp"]) <= 450 and
                not b.is_game_over(claim_draw=True) and b.legal_moves.count() > 8):
            rows.append((len(rows), r))
            seen.add(r["game"])
        if len(rows) == a.positions:
            break
    with TemporaryDirectory() as tmp:
        cfg = json.loads((ROOT / "config.json").read_text())
        cfg.pop("opening_book", None)
        for k in ("position_model", "value_head"):
            cfg[k] = str(ROOT / cfg[k])
        if a.strict:
            cfg["late_move_reduction"] = False
        profiles = [str(Path(tmp) / f"{i}.json") for i in range(2)]
        for i, path in enumerate(profiles):
            Path(path).write_text(json.dumps({**cfg, "deep_ordering": bool(i) and a.mode!="probe",
                                                    "root_probe": bool(i) and a.mode!="order"}))
        jobs = [(str(a.binary.resolve()), str(a.stockfish.resolve()), profiles, a.depth,
                 a.strict, rows[i::a.jobs]) for i in range(a.jobs)]
        with ProcessPoolExecutor(a.jobs) as ex:
            data = [x for part in ex.map(evaluate, jobs) for x in part]
    s = {"positions": len(data), "depth": a.depth, "strict": a.strict,
         "same_move": sum(r["before"]["move"] == r["after"]["move"] for r in data),
         "same_score": sum(r["before"]["score"] == r["after"]["score"] for r in data)}
    for tag in ("before", "after"):
        s[tag] = {"median_ms": round(float(np.median([r[tag]["ms"] for r in data])), 2),
                  "p90_ms": round(float(np.percentile([r[tag]["ms"] for r in data], 90)), 2),
                  "median_nodes": round(float(np.median([r[tag]["nodes"] for r in data])), 2)}
        if not a.strict:
            s[tag]["mean_loss_cp"] = round(float(np.mean([r[tag]["loss_cp"] for r in data])), 2)
            s[tag]["errors_150cp"] = sum(r[tag]["loss_cp"] >= 150 for r in data)
    s["median_node_ratio"] = round(float(np.median([r["after"]["nodes"] / r["before"]["nodes"] for r in data])), 4)
    s["median_ms_ratio"] = round(float(np.median([r["after"]["ms"] / r["before"]["ms"] for r in data])), 4)
    path = ROOT / "accuracy-results" / (f"deep-search-{a.mode}-" + ("strict.json" if a.strict else "depth7.json"))
    path.write_text(json.dumps({"summary": s, "positions": data}, indent=2) + "\n")
    print(s)


if __name__ == "__main__":
    main()
