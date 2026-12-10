"""Distill on quiet teacher search leaves rather than raw, tactically noisy FENs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import random

import chess
import chess.engine
import numpy as np

from teacher_data import key,load
from teacher_fit import N,dataset,metrics,select
from teacher_pairs import tapered
from teacher_arena import run,starts

ROOT=Path(__file__).resolve().parents[1]

def label_leaves(job):
    path,rows=job
    out=[]
    with chess.engine.SimpleEngine.popen_uci(path) as fish:
        fish.configure({"Threads":1,"Hash":24})
        for r in rows:
            b=chess.Board(r["fen"])
            first=fish.analyse(b,chess.engine.Limit(nodes=20000))
            pv=first.get("pv",[])
            if len(pv)<4:continue
            used=0
            for m in pv[:7]:
                b.push(m);used+=1
                if used>=3 and not b.is_check() and not any(b.is_capture(k) or k.promotion for k in b.legal_moves):
                    break
            if b.is_check() or used<3 or b.is_game_over(claim_draw=True):continue
            # At most one ordinary capture is allowed in fallback leaves.
            if sum(b.is_capture(m) for m in b.legal_moves)>1:continue
            grade=fish.analyse(b,chess.engine.Limit(nodes=35000))["score"].white().score(mate_score=1200)
            if abs(grade)>750:continue
            out.append({"fen":b.fen(),"cp":grade,"game":r["game"],"source":r["fen"]})
    return out

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("stockfish");a.add_argument("binary",type=Path);a.add_argument("data",type=Path)
    a.add_argument("--jobs",type=int,default=6)
    q=a.parse_args();d=q.data.resolve()
    train,valid,test=[load(d/f"{n}-labelled.json.gz") for n in ("training","validation","fresh-test")]
    exclude={key(r["fen"]) for r in valid["rows"]+test["rows"]}
    rows=list(train["rows"]);random.Random(13129).shuffle(rows)
    rows=[r for r in rows if abs(r["cp"])<650][:2400]
    with ProcessPoolExecutor(4) as pool:
        collected=[r for batch in pool.map(label_leaves,[(q.stockfish,rows[i::4]) for i in range(4)]) for r in batch]
    quiet=[];seen=set()
    for r in collected:
        k=key(r["fen"])
        if k not in exclude and k not in seen:
            seen.add(k);quiet.append(r)
    assert len(quiet)>=100
    with gzip.open(d/"quiet-training-leaves.json.gz","wt") as f:json.dump(quiet,f)
    print("quiet training leaves",len(quiet),flush=True)
    base=json.loads((ROOT/"model/position.json").read_text())
    prior=np.r_[base["middle"],base["end"]]
    x=select(np.asarray([tapered(r["fen"]) for r in quiet]),N)
    y=np.asarray([r["cp"] for r in quiet])
    tx,ty,_=dataset(d/"training-labelled.json.gz");tx=select(tx,N)
    vx,vy,vs=dataset(d/"validation-labelled.json.gz");vx=select(vx,N)
    best=float("inf")
    for qw in (1.0,2.5,5.0):
        for ridge in (70,180,420):
            w=prior.copy()
            for _ in range(4):
                a=.65*np.minimum(1,230/np.maximum(1,abs(ty-tx@w)))
                b=qw*np.minimum(1,175/np.maximum(1,abs(y-x@w)))
                w=prior+np.linalg.solve(tx.T@(tx*a[:,None])+x.T@(x*b[:,None])+ridge*np.eye(2*N),
                                        tx.T@(a*(ty-tx@prior))+x.T@(b*(y-x@prior)))
            err=metrics(vy,vx@w,vs)["mae"]
            if err<best:
                best=err;bestw=w;settings={"quiet_weight":qw,"ridge":ridge}
    model={"version":1,"middle":bestw[:N].round(4).tolist(),"end":bestw[N:].round(4).tolist(),
           "training":{"source":"Stockfish 19 quiet search leaves and base positions","quiet_leaves":len(quiet),**settings}}
    (d/"teacher-quiet.json").write_text(json.dumps(model,indent=2)+"\n")
    vx,vy,vs=dataset(d/"fresh-test-labelled.json.gz")
    (d/"fresh-quiet-results.json").write_text(json.dumps(metrics(vy,select(vx,N)@bestw,vs),indent=2)+"\n")
    # Match the final strong candidate from the previous pass, on unused fresh seeds.
    import time
    while not (d/"final-summary.json").exists():time.sleep(2)
    final=json.loads((d/"final-summary.json").read_text())
    inc=final["selected"]
    used=set()
    for p in d.glob("*.json"):
        raw=json.loads(p.read_text())
        if isinstance(raw,dict):
            used.update(r["id"] for r in raw.get("starts",[]))
    with gzip.open(d/"tactics-training-pairs.json.gz","rt") as f:
        blocked=seen|{key(r[k]) for r in json.load(f) for k in ("root","good","bad")}
    roster=[r for r in starts(d,21,2456139,used) if key(r["fen"]) not in blocked][:15]
    assert len(roster)>=12
    (d/"arena-teacher-quiet.json").write_text(json.dumps({"position_model":"teacher-quiet.json"},indent=2)+"\n")
    match=run(str(q.binary.resolve()),d,("teacher-quiet",inc),"teacher-quiet-match",roster,q.jobs,55,170)
    print("Quiet leaf evaluation result",match,flush=True)
if __name__=="__main__":main()
