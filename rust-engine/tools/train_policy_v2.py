"""Distill a cheap move-ordering policy from Stockfish's top three legal moves."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random

import chess
import chess.engine
import numpy as np
from teacher_data import key, load, save
from train_ranker import evaluate, features

ROOT = Path(__file__).resolve().parents[1]


def label(job):
    binary, rows = job
    labelled = []
    with chess.engine.SimpleEngine.popen_uci(binary) as sf:
        sf.configure({"Threads": 1, "Hash": 16})
        for r in rows:
            b = chess.Board(r["fen"])
            if b.is_game_over(claim_draw=True) or b.legal_moves.count() < 6:
                continue
            info = sf.analyse(b, chess.engine.Limit(nodes=12000), multipv=3)
            moves = [x["pv"][0].uci() for x in info if x.get("pv")]
            score = [x["score"].pov(b.turn).score(mate_score=2000) for x in info if x.get("pv")]
            if len(moves) == 3:
                labelled.append({"fen": r["fen"], "game": r["game"], "moves": moves, "scores": score})
    return labelled


def make(rows):
    x, indices, labels, target = [], [], [], []
    for i, r in enumerate(rows):
        b = chess.Board(r["fen"])
        legal = list(b.legal_moves)
        base = evaluate(b)
        a = np.array([features(b, m, base) for m in legal])
        y = np.full(len(legal), 0.)
        for move, score in zip(r["moves"], r["scores"]):
            y[legal.index(chess.Move.from_uci(move))] = np.exp(np.clip((score-r["scores"][0])/38, -10, 0))
        y /= y.sum()
        x.extend(a)
        indices.extend([i] * len(a))
        target.extend(y)
        labels.append((a, legal.index(chess.Move.from_uci(r["moves"][0]))))
    return np.array(x), np.array(indices), np.array(target), labels


def metrics(model, rows):
    exact, top3, mean_rank = [], [], []
    for a, i in rows:
        scores = a @ model
        order = np.argsort(-scores, kind="stable")
        rank = int(np.flatnonzero(order == i)[0]) + 1
        exact.append(rank == 1)
        top3.append(rank <= 3)
        mean_rank.append(rank)
    return {"positions": len(rows), "top1": round(float(np.mean(exact)), 4),
            "top3": round(float(np.mean(top3)), 4), "mean_rank": round(float(np.mean(mean_rank)), 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stockfish")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    d, dest = ROOT/"teacher-results", ROOT/"speed-results"
    input_sets = {
        "train": load(d/"training-labelled.json.gz")["rows"],
        "validation": load(d/"validation-labelled.json.gz")["rows"],
        "unseen": load(dest/"king-distance-unseen.json.gz")["rows"],
    }
    assert len(set.union(*(set(key(r["fen"]) for r in v) for v in input_sets.values()))) == sum(map(len, input_sets.values()))
    data = {}
    with ProcessPoolExecutor(args.jobs) as pool:
        for name, limit in (("train", 1380), ("validation", 330), ("unseen", 232)):
            rows = list(input_sets[name])
            random.Random(8144).shuffle(rows)
            rows = rows[:limit]
            result = [r for batch in pool.map(label, [(args.stockfish, rows[j::args.jobs])
                                                      for j in range(args.jobs)]) for r in batch]
            save(dest/f"policy-{name}.json.gz", result)
            data[name] = make(result)
            print(name, len(result), flush=True)
    prior = np.asarray(json.loads((ROOT/"model/move_order.json").read_text())["weights"])
    x, idx, y, examples = data["train"]
    best = None
    for reg in (.001, .008, .035):
        w = prior.copy()
        for _ in range(260):
            logits = np.exp(np.clip(x @ w, -35, 35))
            prob = logits / np.bincount(idx, logits, minlength=len(examples))[idx]
            w -= .6 * (x.T @ (prob-y) / len(examples) + reg*(w-prior))
        dev = metrics(w, data["validation"][3])
        score = (dev["top3"], dev["top1"], -dev["mean_rank"])
        if best is None or score > best[0]:
            best = (score, reg, w)
    _, reg, w = best
    (ROOT/"model/move-policy-v2.json").write_text(json.dumps({
        "version": 1, "teacher": "Stockfish 19 MultiPV 3, 12000 nodes, offline",
        "weights": w.round(7).tolist(), "regularization": reg,
    }, indent=2)+"\n")
    report = {name: {"before": metrics(prior, data[name][3]), "candidate": metrics(w, data[name][3])}
              for name in ("validation", "unseen")}
    (dest/"policy-results.json").write_text(json.dumps(report, indent=2)+"\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()
