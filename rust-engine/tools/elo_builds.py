"""Same-clock, colour-swapped benchmark against Stockfish UCI_Elo anchors."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
from shlex import split

import chess
import chess.engine
import chess.pgn
import numpy as np
from teacher_data import load

ROOT = Path(__file__).resolve().parents[1]


def play(job):
    label, cmd, opp, anchor, seed, white, ms, cap = job
    b = chess.Board()
    for notation in seed["line"]:
        b.push_uci(notation)
    t = object()
    with chess.engine.SimpleEngine.popen_uci(cmd) as bot, chess.engine.SimpleEngine.popen_uci(opp) as sf:
        sf.configure({"Threads": 1, "Hash": 16, "UCI_LimitStrength": True, "UCI_Elo": anchor})
        for _ in range(cap):
            if b.outcome(claim_draw=True):
                break
            engine = bot if b.turn == white else sf
            m = engine.play(b, chess.engine.Limit(time=ms / 1000), game=t).move
            assert m in b.legal_moves
            b.push(m)
    outcome = b.outcome(claim_draw=True)
    score = None if outcome is None else (.5 if outcome.winner is None else float(outcome.winner == white))
    pgn = chess.pgn.Game.from_board(b)
    pgn.headers["White"] = label if white else f"Stockfish {anchor}"
    pgn.headers["Black"] = f"Stockfish {anchor}" if white else label
    pgn.headers["Event"] = f"Paired build benchmark, {ms} ms/move"
    pgn.headers["Result"] = outcome.result() if outcome else "*"
    return dict(build=label, anchor=anchor, opening=seed["id"], color="white" if white else "black",
                score=score, pgn=str(pgn))


def estimate(rows):
    scored = [r for r in rows if r["score"] is not None]
    if len(scored) < 4:
        return None
    anchors = np.array([r["anchor"] for r in scored])
    outcomes = np.array([r["score"] for r in scored])
    if not 0 < outcomes.mean() < 1:
        return None
    lo, hi = 600., 3900.
    for _ in range(40):
        guess = (lo+hi)*.5
        expected = 1/(1+10**((anchors-guess)/400))
        if expected.sum() < outcomes.sum():
            lo = guess
        else:
            hi = guess
    return round((lo+hi)*.5)


def summarize(rows):
    ratings = []
    openings = sorted({r["opening"] for r in rows})
    by_game = {i: [r for r in rows if r["opening"] == i] for i in openings}
    rng = random.Random(722148)
    for _ in range(2000):
        sample = [r for i in rng.choices(openings, k=len(openings)) for r in by_game[i]]
        value = estimate(sample)
        if value is not None:
            ratings.append(value)
    raw = estimate(rows)
    return {"estimate": raw,
            "rough_95_pct_cluster_bootstrap": [round(x) for x in np.percentile(ratings,[2.5,97.5])] if ratings else None,
            "wins": sum(r["score"] == 1 for r in rows),
            "draws": sum(r["score"] == .5 for r in rows),
            "losses": sum(r["score"] == 0 for r in rows),
            "unfinished": sum(r["score"] is None for r in rows),
            "anchors": {e: [sum(r["anchor"] == e and r["score"] == x for r in rows)
                            for x in (1,.5,0,None)] for e in sorted({r["anchor"] for r in rows})}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", action="append", required=True, metavar="NAME=COMMAND")
    p.add_argument("--stockfish", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--anchors", nargs="+", type=int, default=[1550,1850,2150,2450])
    p.add_argument("--pairs", type=int, default=3)
    p.add_argument("--ms", type=int, default=28)
    p.add_argument("--ply-cap", type=int, default=156)
    p.add_argument("--workers",type=int,default=8)
    a=p.parse_args()
    builds={name:split(cmd) for name,cmd in (b.split("=",1) for b in a.build)}
    seeds=load(ROOT/"accuracy-results/fresh-sound-final.json.gz")["arena"]
    random.Random(262651).shuffle(seeds)
    assert len(seeds)>=a.pairs*len(a.anchors)
    jobs=[]
    for i, elo in enumerate(a.anchors):
        positions = seeds[i*a.pairs:(i+1)*a.pairs]
        for s in positions:
            for side in (chess.WHITE,chess.BLACK):
                jobs.extend((label, cmd, str(Path(a.stockfish).resolve()), elo, s, side, a.ms, a.ply_cap)
                            for label,cmd in builds.items())
    random.Random(7742).shuffle(jobs)
    finished=[]
    with ProcessPoolExecutor(a.workers) as workers:
        for r in workers.map(play,jobs):
            finished.append(r)
            if len(finished)%16 == 0:
                print(f"{len(finished)}/{len(jobs)}",flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.with_suffix(".pgn").write_text("\n\n".join(r.pop("pgn") for r in finished)+"\n")
    result={label:summarize([r for r in finished if r["build"]==label]) for label in builds}
    full={"ms_per_move":a.ms,"ply_cap":a.ply_cap,"stockfish_anchors":a.anchors,"results":result,"games":finished}
    a.out.write_text(json.dumps(full,indent=2)+"\n")
    print(json.dumps(result, indent=2),flush=True)


if __name__=="__main__":
    main()
