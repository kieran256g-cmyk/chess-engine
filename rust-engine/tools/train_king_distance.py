"""Train an offline king-relative residual and score it on untouched games."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import chess
import numpy as np
from selfplay_fit import features, N
from teacher_data import grade, key, load, sample, save

ROOT = Path(__file__).resolve().parents[1]


def extract(fen, table):
    board = chess.Board(fen)
    phase, ps = features(board)
    slot = np.array([sum((1 if side else -1) *
                          sum(max(0, 5 - chess.square_distance(s, board.king(k)))
                              for s in board.pieces(p, side))
                          for side, k in [(True, white_king), (False, not white_king)])
                     for white_king in (False, True) for p in range(1, 6)])
    x = np.r_[ps[N:], slot]
    return np.r_[x * phase / 24, x * (24 - phase) / 24], ps[:N] @ table[phase]


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("stockfish")
    a.add_argument("--jobs", type=int, default=4)
    o = a.parse_args()
    d = ROOT / "teacher-results"
    out = ROOT / "speed-results"
    out.mkdir(exist_ok=True)
    tr, val, historical_test = [load(d / f"{x}-labelled.json.gz")["rows"]
                                for x in ("training", "validation", "fresh-test")]
    quiet = load(d / "quiet-training-leaves.json.gz")
    train, exact_seen = [], set()
    for r in quiet + tr:
        k = key(r["fen"])
        if k not in exact_seen:
            exact_seen.add(k)
            train.append(r)
    validation_keys = {key(r["fen"]) for r in val}
    assert not (validation_keys & exact_seen)
    testfile = out / "king-distance-unseen.json.gz"
    if not testfile.exists():
        raw = load(d / "confirmation-games.json.gz")
        games = list(raw["games"])
        random.Random(1105723).shuffle(games)
        omit = exact_seen | validation_keys | {key(x["fen"]) for x in historical_test}
        starts = sample(games[:len(games)//2], 312549, 232, 12, omit)
        assert len(starts) >= 160
        save(testfile, {"source_seed": raw["seed"], "nodes": 55000,
                        "rows": grade(o.stockfish, 55000, starts, o.jobs)})
    new_test = load(testfile)["rows"]
    assert not ({key(r["fen"]) for r in new_test} & (exact_seen | validation_keys))
    base = json.loads((ROOT / "model/teacher-quiet.json").read_text())
    p = np.arange(25)[:, None] / 24
    table = np.asarray(base["middle"]) * p + np.asarray(base["end"]) * (1 - p)
    table = np.sign(table) * np.floor(abs(table) + .5)

    def matrix(rows):
        f = [extract(r["fen"], table) for r in rows]
        x, initial = [np.asarray(i) for i in zip(*f)]
        return x, initial, np.asarray([r["cp"] for r in rows])

    x, baseline, y = matrix(train)
    vx, vb, vy = matrix(val)
    residual = y - baseline
    weighted = np.asarray([2.5 if "source" in r else 1.0 for r in train])
    best = None
    for ridge in (140, 430, 1200, 3600, 10500):
        fit = np.zeros(x.shape[1])
        penalty = np.eye(len(fit)) * ridge
        for _ in range(6):
            scale = weighted * np.minimum(1, 160 / np.maximum(abs(residual - x @ fit), 1))
            fit = np.linalg.solve(x.T @ (x * scale[:, None]) + penalty,
                                  x.T @ (residual * scale))
        error = float(np.mean(abs(vy - vb - vx @ fit)))
        if best is None or error < best[0]:
            best = error, ridge, fit
    _, ridge, fit = best
    fit = fit.round(5)
    model = {**base, "version": 4, "extra_middle": fit[:20].tolist(),
             "extra_end": fit[20:].tolist(),
             "training": {"teacher": "Stockfish 19 offline", "train": len(train),
                          "quiet_leaves": len(quiet), "ridge": ridge}}
    (ROOT / "model/teacher-king-distance.json").write_text(json.dumps(model, indent=2)+"\n")
    report = {}
    for label, rows in (("validation", val), ("historical_test", historical_test), ("new_test", new_test)):
        tx, b, ty = matrix(rows)
        delta = tx @ fit
        report[label] = {"positions": len(rows), "baseline_mae_cp": round(np.mean(abs(ty-b)), 2),
                         "candidate_mae_cp": round(np.mean(abs(ty-b-np.round(delta))), 2),
                         "near_equal_positions": int(np.sum(abs(ty)<=150))}
        mask = abs(ty)<=150
        report[label]["near_equal_mae_cp"] = [round(np.mean(abs(ty[mask]-b[mask]-n[mask])),2)
                                                 for n in (np.zeros(len(ty)), np.round(delta))]
    report["fresh_keys_sha256"] = hashlib.sha256("\n".join(sorted(key(r["fen"]) for r in new_test)).encode()).hexdigest()
    (out/"king-distance-fit.json").write_text(json.dumps(report, indent=2)+"\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()
