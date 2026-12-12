"""Compare fixed-depth wall time, score, move and nodes across release builds."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import random
import statistics
import time

import chess
import chess.engine
from teacher_data import load

ROOT = Path(__file__).resolve().parents[1]


def same_result(infos, depth, fen):
    first = next(iter(infos.values()))
    for name, result in infos.items():
        for k in ("move", "score", "nodes", "depth"):
            assert first[k] == result[k], (depth, fen, name, k, first, result)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine", action="append", required=True, metavar="NAME=PATH")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--depth", type=int, action="append", default=None)
    ap.add_argument("--positions", type=int, default=32)
    args = ap.parse_args()
    depths = args.depth or [2, 7]
    cfg = json.loads((ROOT / "config.json").read_text())
    cfg.pop("opening_book", None)
    cfg.pop("mate_detector", None)
    for key in ("position_model", "value_head"):
        cfg[key] = str(ROOT / cfg[key])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    config_path = args.out.with_suffix(".config.json")
    config_path.write_text(json.dumps(cfg))
    given = [entry.split("=", 1) for entry in args.engine]
    labels = [name for name, _ in given]
    rng = random.Random(3640761)
    file = ROOT / "accuracy-results/fresh-sound-final.json.gz"
    pack = load(file)
    rows = list(pack["rows"])
    rng.shuffle(rows)
    boards = []
    games = set()
    for row in rows:
        b = chess.Board(row["fen"])
        if row["game"] in games or b.is_game_over(claim_draw=True) or b.legal_moves.count() < 8:
            continue
        boards.append(b)
        games.add(row["game"])
        if len(boards) >= args.positions:
            break
    boards += [chess.Board(f) for f in [
        "r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1",
        "r3k2r/8/8/8/3Pp3/8/8/R3K2R b KQkq d3 0 1",
        "8/1P4k1/8/8/8/8/6p1/1K6 w - - 0 1",
        "7k/8/8/2Q5/8/6K1/8/8 w - - 1 1",
    ]]
    summary, detail = {}, {}
    with ExitStack() as stack:
        engines = {name: stack.enter_context(chess.engine.SimpleEngine.popen_uci(
            [str(Path(exe).resolve()), "--config", str(config_path.resolve())]))
            for name, exe in given}
        for d in depths:
            data = []
            for i, b in enumerate(boards):
                result = {}
                for j in range(len(labels)):
                    name = labels[(i+j) % len(labels)]
                    start = time.perf_counter()
                    r = engines[name].play(b, chess.engine.Limit(depth=d),
                                          game=object(), info=chess.engine.INFO_ALL)
                    elapsed = (time.perf_counter() - start) * 1000
                    assert r.move in b.legal_moves
                    result[name] = {"ms": elapsed, "depth": r.info["depth"], "move": r.move.uci(),
                                    "score": str(r.info["score"].relative), "nodes": r.info["nodes"]}
                same_result(result, d, b.fen())
                data.append({"fen": b.fen(), **result})
            base = labels[0]
            s = {}
            for name in labels:
                times = sorted(x[name]["ms"] for x in data)
                s[name] = {"median_ms": round(statistics.median(times), 3),
                           "p90_ms": round(statistics.quantiles(times, n=10)[8], 3),
                           "paired_time_ratio": round(statistics.median(
                               x[name]["ms"] / x[base]["ms"] for x in data), 4),
                           "total_time_ratio": round(sum(times)/sum(x[base]["ms"] for x in data),4)}
            summary[d], detail[d] = s, data
            print(d, len(data), s, flush=True)
    args.out.write_text(json.dumps({"positions": len(boards), "summary": summary,
                                    "details": detail}, indent=2) + "\n")


if __name__ == "__main__":
    main()
