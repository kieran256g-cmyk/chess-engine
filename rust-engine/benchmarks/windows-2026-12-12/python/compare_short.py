"""Matched book comparison. Five CCRL anchors; resample each colour-paired opening."""
import collections
import json
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / "packages"))
import chess
import chess.pgn

BASE = ROOT / "runs" / "full-20261212-184304-e18f1a"
IDS = ("wyldchess", "barbarossa", "blunder", "tofiks", "puffin", "stockfish-limited")
RATINGS = (2602, 2621, 2662, 2774, 2978)
NAME = "Kieran Rust afe81d7"

def key(board):
    return " ".join(board.fen().split()[:4])

def load(filename):
    rows = {}
    with filename.open(encoding="utf-8-sig") as f:
        while game := chess.pgn.read_game(f):
            h = game.headers
            round_id = int(h["Round"])
            if round_id > 20:
                continue
            if game.errors or h["TimeControl"] != "10+0.1":
                raise ValueError(f"Invalid game in {filename}: {h}")
            if NAME not in (h["White"], h["Black"]):
                raise ValueError(f"Wrong candidate in {filename}")
            white = h["White"] == NAME
            result = {"1-0": 1.0 if white else 0.0, "0-1": 0.0 if white else 1.0, "1/2-1/2": 0.5}[h["Result"]]
            opening = tuple(node.move.uci() for node in game.mainline() if node.ply() <= 16)
            if len(opening) != 16 or (round_id, white) in rows:
                raise ValueError(f"Invalid opening or duplicate in {filename}")
            rows[(round_id, white)] = result, opening, game
    if len(rows) != 40:
        raise ValueError(f"{filename} has {len(rows)} of 40 expected games")
    return rows

def estimate(points):
    if sum(points) <= 0 or sum(points) >= 200:
        return None
    lo, hi = 0.0, 4500.0
    for _ in range(25):
        mid = (lo + hi) / 2
        expected = sum(40/(1+10**((anchor-mid)/400)) for anchor in RATINGS)
        if expected < sum(points):
            lo = mid
        else:
            hi = mid
    return round((lo+hi)/2, 1)

def summary(scores):
    c = collections.Counter(scores)
    return {"W": c[1], "D": c[0.5], "L": c[0], "points": sum(scores)}

def percentile(seq, q):
    seq = sorted(seq)
    return round(seq[round((len(seq)-1)*q)], 1)

def count_book_moves(game, book):
    candidate = game.headers["White"] == NAME
    count = 0
    for node in game.mainline():
        if node.ply() <= 16 or node.parent.board().turn != candidate:
            continue
        if node.ply() > 24:
            break
        expected = book.get(key(node.parent.board()))
        if expected != node.move.uci() or node.comment:
            break
        count += 1
    return count

def main():
    run = Path(sys.argv[1])
    book = {
        key(chess.Board(e["fen"])): e.get("sharp_move") or e["move"]
        for e in json.loads((ROOT / "Candidate-afe81d7" / "opening" / "book-gauntlet-extensions.json").read_text())["entries"]
    }
    detail = {}
    datasets = []
    book_counts = collections.Counter()
    for opponent in IDS:
        before, after = (load(folder / f"{opponent}.pgn") for folder in (BASE, run))
        if {k:v[1] for k,v in before.items()} != {k:v[1] for k,v in after.items()}:
            raise ValueError(f"Opening mismatch for {opponent}")
        pairs = []
        for rd in range(1, 21):
            indexes = [(rd, True), (rd, False)]
            pairs.append(tuple(sum(x[k][0] for k in indexes) for x in (before, after)))
        datasets.append(pairs)
        count_list = [count_book_moves(game, book) for _, _, game in after.values()]
        book_counts.update(count_list)
        detail[opponent] = {
            "off": summary([r[0] for r in before.values()]),
            "on": summary([r[0] for r in after.values()]),
            "games_using_book": sum(x>0 for x in count_list),
        }
    off = estimate([sum(p[0] for p in d) for d in datasets[:5]])
    on = estimate([sum(p[1] for p in d) for d in datasets[:5]])
    rng = random.Random(1234)
    ratings = []
    zero_draws = 0
    for _ in range(5000):
        totals = []
        for d in datasets[:5]:
            sample = rng.choices(d, k=20)
            totals.append(tuple(sum(p[i] for p in sample) for i in range(2)))
        o, n = [estimate([p[i] for p in totals]) for i in range(2)]
        if o is not None and n is not None:
            ratings.append((o, n, n-o))
        else:
            zero_draws += 1
    result = {
        "method": "Fixed-anchor logistic score fit with draws as half points; percentile interval resamples same-opening colour pairs within each opponent. Stockfish is not an anchor. Not Ordo.",
        "off": off, "on": on,
        "delta": None if off is None or on is None else round(on-off,1),
        "bootstrap_boundary_samples": zero_draws,
        "bootstrap_ci": {name:[percentile([t[i] for t in ratings],q) for q in (0.025,0.975)] for i,name in enumerate(("off","on","delta"))} if ratings else None,
        "opponents":detail, "book_move_counts":dict(sorted(book_counts.items()))
    }
    (run / "paired-book-comparison.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))
if __name__ == "__main__":
    main()
