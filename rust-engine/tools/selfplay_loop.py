"""Self-play, train one challenger, and promote only with >60% outright wins."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from itertools import count
from pathlib import Path
import random
import shutil
import subprocess
import sys

import chess
import chess.engine
import chess.pgn

ROOT=Path(__file__).resolve().parents[1]
ARENA=(
    "", "e4 e5 Nf3 Nc6 Bb5 a6", "e4 e5 Nf3 Nc6 Bc4 Nf6", "e4 e5 Nf3 Nc6 d4 exd4",
    "e4 e5 f4 exf4 Nf3 d6", "e4 c5 Nf3 d6 d4 cxd4", "e4 c5 Nc3 Nc6 g3 g6",
    "e4 c5 c3 Nf6 e5 Nd5", "e4 c6 d4 d5 Nc3 dxe4", "e4 c6 d4 d5 e5 Bf5",
    "e4 e6 d4 d5 Nc3 Nf6", "e4 e6 d4 d5 exd5 exd5", "e4 d5 exd5 Qxd5 Nc3 Qa5",
    "e4 d6 d4 Nf6 Nc3 g6", "e4 Nf6 e5 Nd5 d4 d6", "d4 d5 c4 c6 Nc3 Nf6",
    "d4 d5 c4 e6 Nc3 Nf6", "d4 Nf6 c4 e6 Nc3 Bb4", "d4 Nf6 c4 g6 Nc3 Bg7",
    "d4 Nf6 c4 g6 Nc3 d5", "d4 Nf6 c4 e6 Nf3 b6", "d4 f5 g3 Nf6 Bg2 g6",
    "d4 Nf6 Nf3 g6 Bf4 Bg7", "c4 e5 Nc3 Nf6 g3 d5", "c4 Nf6 Nc3 e5 Nf3 Nc6",
    "Nf3 d5 g3 Nf6 Bg2 c5", "b3 d5 Bb2 Nf6 e3 e6", "e4 e5 Nc3 Nf6 f4 d5",
    "d4 d5 c4 dxc4 Nf3 Nf6", "d4 Nf6 c4 c5 d5 e6", "e4 c5 Nf3 Nc6 Bb5 g6",
    "e4 g6 d4 Bg7 Nf3 d6",
)


def arena(job):
    binary, champion, challenger, i, color, depth, cap, ply_extra = job
    opening=ARENA[i]
    b=chess.Board()
    for san in opening.split():
        b.push_san(san)
    if ply_extra:
        rng=random.Random(ply_extra)
        for _ in range(2):
            b.push(rng.choice(list(b.legal_moves)))
    token=object()
    with chess.engine.SimpleEngine.popen_uci([binary,"--config",champion]) as old,          chess.engine.SimpleEngine.popen_uci([binary,"--config",challenger]) as new:
        for _ in range(cap):
            if b.outcome(claim_draw=True):
                break
            eng=new if b.turn==color else old
            move=eng.play(b,chess.engine.Limit(depth=depth),game=token).move
            if move not in b.legal_moves:
                raise RuntimeError(f"Illegal arena move: {move}")
            b.push(move)
    status=b.outcome(claim_draw=True)
    outcome="unfinished" if status is None else ("draw" if status.winner is None else
                                                "win" if status.winner==color else "loss")
    pgn=chess.pgn.Game.from_board(b)
    pgn.headers["Result"]=status.result() if status else "*"
    pgn.headers["White"]="Challenger" if color else "Champion"
    pgn.headers["Black"]="Champion" if color else "Challenger"
    pgn.headers["Event"]=f"Self-play evaluator promotion, depth {depth}, opening pair {i+1}"
    return {"pair":i+1,"challenger_color":"white" if color else "black","result":outcome,
            "reason":status.termination.name if status else "PLY_CAP","pgn":str(pgn)}


def call(*args):
    subprocess.run([sys.executable,*map(str,args)],check=True)


def config(path, weights):
    path.write_text(json.dumps({"position_model":str(weights.resolve())},indent=2)+"\n")


def promote(wins, completed):
    return completed>0 and wins*5>completed*3


def select_strongest(incumbent, candidate, wins, losses, completed):
    # Draws count in the win-rate denominator, but cancel for comparing
    # head-to-head scores. With insufficient completed games, retain incumbent.
    return candidate if completed >= 32 and wins > losses else incumbent


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--starting-model",type=Path,default=ROOT/"model/position.json")
    p.add_argument("--initial-games",type=Path)
    p.add_argument("--games",type=int,default=216)
    p.add_argument("--jobs",type=int,default=7)
    p.add_argument("--depth",type=int,default=4)
    p.add_argument("--pairs",type=int,choices=range(16,33),default=24)
    a=p.parse_args()
    out=a.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    if (out/"summary.json").exists():
        raise SystemExit("Choose a new output directory; previous results are preserved.")
    current=out/"champion-00.json"
    shutil.copyfile(a.starting_model,current)
    summary=[]
    for generation in count(1):
        name=f"round-{generation:02}"
        games=out/f"{name}-training.json.gz"
        old_config=out/f"{name}-champion-config.json"
        new_config=out/f"{name}-challenger-config.json"
        candidate=out/f"{name}-challenger.json"
        config(old_config,current)
        if generation==1 and a.initial_games:
            shutil.copyfile(a.initial_games,games)
        else:
            call(ROOT/"tools/selfplay_collect.py",a.binary.resolve(),games,"--games",a.games,
                 "--jobs",a.jobs,"--seed",87123+generation*8003,"--depth",a.depth,
                 "--max-plies",155,"--config",old_config)
        call(ROOT/"tools/selfplay_fit.py",games,current,candidate)
        config(new_config,candidate)
        order=list(range(len(ARENA)))
        random.Random(1531+generation).shuffle(order)
        roster=order[:a.pairs]
        jobs=[(str(a.binary.resolve()),str(old_config),str(new_config),i,c,a.depth,220,0)
              for i in roster for c in (chess.WHITE,chess.BLACK)]
        print(name,"testing",len(jobs),"games",flush=True)
        with ProcessPoolExecutor(a.jobs) as pool:
            rows=list(pool.map(arena,jobs))
            complete=sum(r["result"]!="unfinished" for r in rows)
            if complete<32:
                # Rerun unfinished pairings at longer horizon and add unused opening pairs.
                unfinished=[i for i,r in enumerate(rows) if r["result"]=="unfinished"]
                retry=[(*jobs[i][:6],320,0) for i in unfinished]
                for i,new in zip(unfinished,pool.map(arena,retry)):
                    rows[i]=new
                extra=[(str(a.binary.resolve()),str(old_config),str(new_config),i,c,a.depth,320,0)
                       for i in order[a.pairs:] for c in (chess.WHITE,chess.BLACK)]
                rows.extend(pool.map(arena,extra))
        tally=Counter(r["result"] for r in rows)
        completed=tally["win"]+tally["draw"]+tally["loss"]
        passed=completed>=32 and promote(tally["win"],completed)
        (out/f"{name}-arena.pgn").write_text("\n\n".join(row.pop("pgn") for row in rows)+"\n")
        (out/f"{name}-arena.json").write_text(json.dumps(rows,indent=2)+"\n")
        entry={"round":generation,"champion_before":current.name,"challenger":candidate.name,
               "wins":tally["win"],"draws":tally["draw"],"losses":tally["loss"],"unfinished":tally["unfinished"],
               "completed":completed,"win_pct":round(100*tally["win"]/completed,3) if completed else None,
               "promoted":passed,"stop_reason":None if passed else (
                   "insufficient completed games" if completed<32 else "did not exceed 60% wins")}
        if passed:
            current=out/f"champion-{generation:02}.json"
            shutil.copyfile(candidate,current)
        entry["champion_after"]=current.name
        if not passed:
            strongest=select_strongest(current,candidate,tally["win"],tally["loss"],completed)
            entry["strongest_at_stop"]=strongest.name
        summary.append(entry)
        (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
        print(json.dumps(entry),flush=True)
        if not passed:
            shutil.copyfile(strongest,out/"final-strongest.json")
            return


if __name__=="__main__":
    main()
