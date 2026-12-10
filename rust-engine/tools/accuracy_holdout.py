"""Generate teacher-only test games with seed disjoint from older training games."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import random
from pathlib import Path

import chess
import chess.engine
from teacher_data import key, load, save, grade

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "accuracy-results"
SEED = 202612104117


def game_pack(job):
    sf, shard, seed, sound = job
    rng = random.Random(seed + shard)
    rows, starts = [], []
    with chess.engine.SimpleEngine.popen_uci(sf) as fish:
        fish.configure({"Threads": 1, "Hash": 16})
        for n in range(10):
            b = chess.Board()
            ident = f"accuracy-{seed}-{shard}-{n}"
            line = []
            token = object()
            for ply in range(64):
                if b.is_game_over(claim_draw=True):
                    break
                if ply == 12:
                    starts.append({"id": ident, "fen": b.fen(), "line": list(line)})
                if n < 7 and ply >= 14 and (ply + n) % 4 == 0:
                    rows.append((b.fen(), ident))
                if sound and (ply < 10 or (ply < 34 and rng.random() < .12)):
                    infos = fish.analyse(b, chess.engine.Limit(nodes=7000), multipv=3)
                    scores = [(x["pv"][0], x["score"].pov(b.turn).score(mate_score=3000))
                              for x in infos if x.get("pv")]
                    m = rng.choice([m for m, s in scores if s >= scores[0][1]-85])
                elif not sound and (ply < 6 or (ply < 48 and rng.random() < .16)):
                    allowed = list(b.legal_moves)
                    m = rng.choice(allowed)
                else:
                    m = fish.play(b, chess.engine.Limit(nodes=3200), game=token).move
                b.push(m)
                line.append(m.uci())
    return rows, starts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stockfish")
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--output", default="fresh.json.gz")
    p.add_argument("--sound", action="store_true")
    p.add_argument("--limit",type=int,default=400)
    a = p.parse_args()
    OUT.mkdir(exist_ok=True)
    data = ROOT / "teacher-results"
    exclusions = {key(r["fen"]) for n in ("training", "validation", "fresh-test")
                  for r in load(data / f"{n}-labelled.json.gz")["rows"]}
    exclusions |= {key(r["fen"]) for r in load(data / "quiet-training-leaves.json.gz")}
    exclusions |= {key(r["fen"]) for r in load(ROOT/"speed-results/king-distance-unseen.json.gz")["rows"]}
    for file in OUT.glob("fresh*.json.gz"):
        if file.name != a.output:
            exclusions |= {key(r["fen"]) for r in load(file)["rows"]}
    with ProcessPoolExecutor(a.jobs) as pool:
        output = list(pool.map(game_pack, [(a.stockfish, j, a.seed, a.sound) for j in range(a.jobs)]))
    raw = [r for positions, _ in output for r in positions]
    starts = [s for _, games in output for s in games if int(s["id"].split("-")[-1]) >= 7]
    random.Random(a.seed).shuffle(raw)
    selected = []
    for fen, gid in raw:
        k = key(fen)
        if k not in exclusions:
            selected.append((fen, gid))
            exclusions.add(k)
        if len(selected) == a.limit:
            break
    assert len(selected) == a.limit
    nodes = 55000 if "training" in a.output else 80000
    test = grade(a.stockfish, nodes, selected, a.jobs)
    assert not ({r["game"] for r in test} & {s["id"] for s in starts})
    digest = hashlib.sha256("\n".join(sorted(key(r["fen"]) for r in test)).encode()).hexdigest()
    save(OUT/a.output, {"seed": a.seed, "nodes": nodes, "rows": test,
                             "fresh_hash": digest, "arena": starts})
    print("Frozen new test:", len(test), "positions,", len(starts), "unused arena starts", flush=True)


if __name__ == "__main__":
    main()
