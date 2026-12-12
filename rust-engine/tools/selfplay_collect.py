"""Generate reproducible games and search targets with the Rust engine only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import random

import chess
import chess.engine

PREFIXES = (
    "", "e4 e5", "d4 d5", "e4 c5", "e4 e6", "e4 c6", "e4 d6",
    "d4 Nf6", "d4 f5", "c4 e5", "Nf3 Nf6", "b3 e5", "g3 d5",
    "e4 Nf6", "e4 d5", "e4 g6", "d4 d5 c4 dxc4", "c4 c5",
)


def collect(job):
    binary, group, seed, depth, cap, config = job
    out = []
    # Use the engine's depth setting so normal play also honours the mate detector.
    cmd = [binary, "--depth", str(depth)] + (["--config", config] if config else [])
    with chess.engine.SimpleEngine.popen_uci(cmd) as engine:
        for i in group:
            rng = random.Random(seed + i)
            b = chess.Board()
            opening = PREFIXES[i % len(PREFIXES)]
            for m in opening.split():
                b.push_san(m)
            rows, moves = [], [m.uci() for m in b.move_stack]
            # Each game runs with its own UCI newgame boundary, with both colours
            # played by the same snapshot. Early random alternatives add diversity.
            token = object()
            plies = 0
            for ply in range(cap):
                outcome = b.outcome(claim_draw=True)
                if outcome:
                    break
                play = engine.play(b, chess.engine.Limit(),
                                   game=token, info=chess.engine.INFO_SCORE)
                # An opening-book reply is a move without a search target.
                if "score" in play.info and ply % 2 == (i // len(PREFIXES)) % 2:
                    score = play.info["score"].white().score(mate_score=800)
                    rows.append((b.fen(), max(-750, min(750, score)), ply))
                chosen = play.move
                if chosen not in b.legal_moves:
                    raise RuntimeError(f"Illegal training move: {chosen}")
                if "score" in play.info and ply < 25 and rng.random() < 0.13:
                    legal = list(b.legal_moves)
                    # Exclude underpromotions and cap opening exploration to plausible
                    # central/developing moves plus captures, if enough are available.
                    plausible = [m for m in legal if (b.is_capture(m) or m.to_square in
                        (chess.C3,chess.D3,chess.E3,chess.F3,chess.C4,chess.D4,chess.E4,chess.F4,
                         chess.C5,chess.D5,chess.E5,chess.F5,chess.C6,chess.D6,chess.E6,chess.F6))]
                    if len(plausible)>2:
                        chosen = rng.choice(plausible)
                b.push(chosen)
                plies += 1
                moves.append(chosen.uci())
            outcome = b.outcome(claim_draw=True)
            result = None if outcome is None else (0 if outcome.winner is None else 1 if outcome.winner else -1)
            out.append({"id":i, "result":result, "opening":opening, "plies":plies,
                        "moves":moves, "samples":rows})
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary")
    p.add_argument("out",type=Path)
    p.add_argument("--games",type=int,default=216)
    p.add_argument("--jobs",type=int,default=7)
    p.add_argument("--seed",type=int,default=87123)
    p.add_argument("--depth",type=int,default=4)
    p.add_argument("--max-plies",type=int,default=150)
    p.add_argument("--config")
    a=p.parse_args()
    groups=[(a.binary,list(range(i,a.games,a.jobs)),a.seed,a.depth,a.max_plies,a.config)
            for i in range(a.jobs)]
    with ProcessPoolExecutor(a.jobs) as pool:
        results=[g for batch in pool.map(collect,groups) for g in batch]
    results.sort(key=lambda g:g["id"])
    with gzip.open(a.out,"wt") as f:
        json.dump({"seed":a.seed, "depth":a.depth, "games":results},f)
    print(len(results),"games;",sum(g["result"] is not None for g in results),
          "finished;",sum(len(g["samples"]) for g in results),"positions",flush=True)


if __name__=="__main__":
    main()
