"""Compare trained weights to the incumbent with identical search and no clock."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path
import random
import tempfile

import chess
import chess.engine
import chess.pgn

from teacher_data import load

ROOT=Path(__file__).resolve().parents[1]


def play(job):
    binary, before, after, seed, white, depth = job
    b=chess.Board()
    for m in seed["line"]:
        b.push_uci(m)
    token=object()
    with chess.engine.SimpleEngine.popen_uci([binary,"--config",before]) as old, \
         chess.engine.SimpleEngine.popen_uci([binary,"--config",after]) as new:
        while b.outcome(claim_draw=True) is None:
            active=new if b.turn==white else old
            move=active.play(b,chess.engine.Limit(depth=depth),game=token).move
            if move not in b.legal_moves:
                raise ValueError(f"Illegal move: {move}")
            b.push(move)
    outcome=b.outcome(claim_draw=True)
    pgn=chess.pgn.Game.from_board(b)
    pgn.headers["Event"]=f"Offline forcing round vs incumbent, depth {depth}, no clock"
    pgn.headers["White"]="forcing-trained" if white else "incumbent"
    pgn.headers["Black"]="incumbent" if white else "forcing-trained"
    pgn.headers["Result"]=outcome.result()
    return dict(opening=seed["id"],color="white" if white else "black",
                score=.5 if outcome.winner is None else int(outcome.winner==white),
                termination=outcome.termination.name,pgn=str(pgn))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("binary",type=Path)
    ap.add_argument("--head",default="model/neural-value-forcing.json")
    ap.add_argument("--incumbent",default="model/neural-value-sound.json")
    ap.add_argument("--reference-config",type=Path)
    ap.add_argument("--candidate-config",type=Path)
    ap.add_argument("--pack",default="fresh-forcing-test.json.gz")
    ap.add_argument("--name",default="forcing-fixed-depth")
    ap.add_argument("--depth",type=int,default=6)
    ap.add_argument("--pairs",type=int,default=12)
    ap.add_argument("--jobs",type=int,default=8)
    args=ap.parse_args()
    out=ROOT/"accuracy-results"
    hold=load(out/args.pack)
    starts=list(hold["arena"]);random.Random(400533).shuffle(starts);starts=starts[:args.pairs]
    def load_profile(path, head):
        if path is None:
            cfg=json.loads((ROOT/"config.json").read_text())
            cfg["value_head"]=head
            relative=ROOT
        else:
            cfg=json.loads(path.read_text())
            relative=path.resolve().parent
        cfg.pop("opening_book",None);cfg.pop("mate_detector",None)
        for field in ("position_model","value_head","activity_eval","threat_eval","move_model","tactical_model"):
            if cfg.get(field):cfg[field]=str(relative/cfg[field])
        return cfg
    with tempfile.TemporaryDirectory() as tmp:
        before=Path(tmp)/"incumbent.json"
        before.write_text(json.dumps(load_profile(args.reference_config,args.incumbent)))
        after=Path(tmp)/"candidate.json"
        after.write_text(json.dumps(load_profile(args.candidate_config,args.head)))
        jobs=[(str(args.binary.resolve()),str(before),str(after),s,white,args.depth)
              for s in starts for white in (False,True)]
        results=[]
        with ProcessPoolExecutor(args.jobs) as pool:
            for f in as_completed([pool.submit(play,j) for j in jobs]):
                results.append(f.result())
                if len(results)%4==0:
                    print(f"{len(results)}/{len(jobs)} complete",flush=True)
    results.sort(key=lambda r:(r["opening"],r["color"]))
    report={label:sum(r["score"]==v for r in results) for label,v in (("wins",1),("draws",.5),("losses",0))}
    (out/f"{args.name}.pgn").write_text("\n\n".join(r.pop("pgn") for r in results)+"\n")
    (out/f"{args.name}.json").write_text(json.dumps(
        {"depth":args.depth,"clock":None,"ply_cap":None,"results":report,"games":results},
        indent=2)+"\n")
    print(report,flush=True)


if __name__=="__main__":
    main()
