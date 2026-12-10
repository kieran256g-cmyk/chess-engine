"""Measure depth time and played-move quality against a fixed offline teacher."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import random

import chess
import chess.engine
import numpy as np
from teacher_data import load

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"accuracy-results"


def run_batch(job):
    sf, binary, config, maxdepth, rows = job
    output=[]
    with chess.engine.SimpleEngine.popen_uci(sf) as fish, chess.engine.SimpleEngine.popen_uci(
        [binary,"--config",config]) as engine:
        fish.configure({"Threads":1,"Hash":24})
        for r in rows:
            b=chess.Board(r["fen"])
            guess={}
            with engine.analysis(b,chess.engine.Limit(depth=maxdepth),game=object(),info=chess.engine.INFO_ALL) as a:
                for info in a:
                    if "depth" in info and info.get("pv"):
                        guess[info["depth"]]={"move":info["pv"][0].uci(),"ms":int(info.get("time",0)*1000),
                                              "nodes":info["nodes"]}
            if not guess:continue
            once={chess.Move.from_uci(v["move"]) for v in guess.values()}
            top=fish.analyse(b,chess.engine.Limit(nodes=40000),game=object())
            once.add(top["pv"][0])
            def grade(m):
                v=fish.analyse(b,chess.engine.Limit(nodes=24000),root_moves=[m],game=object())
                return v["score"].pov(b.turn).score(mate_score=1400)
            grades={m.uci():grade(m) for m in sorted(once,key=lambda m:m.uci())}
            best=max(grades.values())
            for depth in range(1,maxdepth+1):
                if depth not in guess:guess[depth]=dict(guess[depth-1])
                guess[depth]["loss_cp"]=best-grades[guess[depth]["move"]]
            output.append({"fen":r["fen"],"depth":guess})
    return output


def time_batch(binary,config,maxdepth,fens):
    # Throughput measurements are serial and avoid concurrent teacher analysis.
    import time
    results=[]
    with chess.engine.SimpleEngine.popen_uci([binary,"--config",config]) as engine:
        for fen in fens:
            b=chess.Board(fen)
            now=time.perf_counter()
            seen={}
            with engine.analysis(b,chess.engine.Limit(depth=maxdepth),game=object(),info=chess.engine.INFO_ALL) as a:
                for info in a:
                    if "depth" in info and info.get("pv"):
                        seen[info["depth"]]=(time.perf_counter()-now)*1000
            for depth in range(1,maxdepth+1):
                if depth not in seen:seen[depth]=seen[depth-1]
            results.append(seen)
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary",type=Path)
    p.add_argument("stockfish")
    p.add_argument("--profile",default="neural-value-sound")
    p.add_argument("--jobs",type=int,default=6)
    p.add_argument("--max-depth",type=int,default=7)
    p.add_argument("--positions",type=int,default=72)
    a=p.parse_args()
    cfg=json.loads((ROOT/f"{a.profile}.json").read_text())
    cfg.pop("opening_book",None);cfg.pop("mate_detector",None)
    for k in ("position_model","value_head"):
        if k in cfg:cfg[k]=str(ROOT/cfg[k])
    c=OUT/"depth-ladder-config.json"
    c.write_text(json.dumps(cfg)+"\n")
    pool=load(OUT/"fresh-sound-final.json.gz")["rows"]
    random.Random(879654).shuffle(pool)
    seen=set()
    rows=[]
    for pos in pool:
        b=chess.Board(pos["fen"])
        if not b.is_game_over(claim_draw=True) and b.legal_moves.count()>=8 and abs(pos["cp"])<290:
            if len(rows)<35 and pos["game"] in seen: continue
            seen.add(pos["game"])
            rows.append(pos)
            if len(rows)==a.positions:break
    cmd=(a.stockfish,str(a.binary.resolve()),str(c.resolve()),a.max_depth)
    with ProcessPoolExecutor(a.jobs) as workers:
        data=[r for chunk in workers.map(run_batch,[(*cmd,rows[i::a.jobs]) for i in range(a.jobs)]) for r in chunk]
    timing=time_batch(*cmd[1:], [r["fen"] for r in rows[:36]])
    summary={}
    for d in range(1,a.max_depth+1):
        vals=[r["depth"][d] for r in data]
        ms=[r[d] for r in timing]
        summary[d]={"mean_teacher_loss_cp":round(float(np.mean([x["loss_cp"] for x in vals])),2),
                    "median_teacher_loss_cp":round(float(np.median([x["loss_cp"] for x in vals])),2),
                    "blunders_150cp":sum(x["loss_cp"]>=150 for x in vals),
                    "time_median_ms":round(float(np.median(ms)),2),
                    "time_p90_ms":round(float(np.percentile(ms,90)),2)}
    (OUT/"depth-ladder.json").write_text(json.dumps({"positions":len(data),"timings":len(timing),
                                                     "summary":summary,"results":data},indent=2)+"\n")
    print(len(data),"positions;",summary,flush=True)


if __name__=="__main__":
    main()
