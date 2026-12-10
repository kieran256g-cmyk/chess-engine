"""Train an evaluator on teacher-graded good and bad moves from the same board."""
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
from teacher_fit import feature_row,metrics,select,dataset,N,EXTRA,ATTACK_NAMES

def choose(job):
    sf,binary,rows,nodes=job
    out=[]
    with chess.engine.SimpleEngine.popen_uci(sf) as fish, chess.engine.SimpleEngine.popen_uci(binary) as v1:
        fish.configure({"Threads":1,"Hash":32})
        for row in rows:
            b=chess.Board(row["fen"])
            if b.legal_moves.count()<4:continue
            best=fish.analyse(b,chess.engine.Limit(nodes=16000))["pv"][0]
            original=v1.play(b,chess.engine.Limit(depth=3)).move
            if best==original:
                shortlist=fish.analyse(b,chess.engine.Limit(nodes=nodes),multipv=3)
            else:
                shortlist=fish.analyse(b,chess.engine.Limit(nodes=nodes),root_moves=[best,original],multipv=2)
            bestpv=shortlist[0]
            worst=shortlist[-1]
            good_cp=bestpv["score"].pov(b.turn).score(mate_score=1100)
            weak_cp=worst["score"].pov(b.turn).score(mate_score=1100)
            if good_cp-weak_cp<55 or (good_cp<-650):continue
            sign=1 if b.turn else -1
            fens=[]
            for info in (bestpv,worst):
                b.push(info["pv"][0]);fens.append(b.fen());b.pop()
            out.append({"root":row["fen"],"game":row["game"],"good":fens[0],"bad":fens[1],
                        "good_cp":sign*max(-850,min(850,good_cp)),
                        "bad_cp":sign*max(-850,min(850,weak_cp))})
    return out

def build(sf,binary,rows,jobs,nodes):
    rng=random.Random(76411);r=list(rows);rng.shuffle(r)
    r=[x for x in r if abs(x["cp"])<=550]
    r=r[:(1150 if nodes<90000 else 240)]
    with ProcessPoolExecutor(jobs) as pool:
        return [r for group in pool.map(choose,[(sf,binary,r[i::jobs],nodes) for i in range(jobs)]) for r in group]

def tapered(fen):
    phase,x=feature_row(chess.Board(fen));f=phase/24
    return np.r_[x*f,x*(1-f)]

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("stockfish");a.add_argument("binary")
    a.add_argument("data",type=Path);a.add_argument("--jobs",type=int,default=5)
    q=a.parse_args()
    root=q.data
    tr,va,te=[load(root/f"{name}-labelled.json.gz") for name in ("training","validation","fresh-test")]
    exclude={key(r["fen"]) for r in va["rows"]+te["rows"]}
    paired_path=root/"tactics-training-pairs.json.gz"
    if not paired_path.exists():
        raw=build(q.stockfish,q.binary,tr["rows"],q.jobs,50000)
        pairs=[r for r in raw if not {key(r["good"]),key(r["bad"])}&exclude]
        with gzip.open(paired_path,"wt") as f: json.dump(pairs,f)
    else:
        with gzip.open(paired_path,"rt") as f:pairs=json.load(f)
    assert len(pairs)>=100
    print("Training counterfactual pairs:",len(pairs),flush=True)
    xx,y,_=dataset(root/"training-labelled.json.gz")
    vx,vy,_=dataset(root/"validation-labelled.json.gz")
    parent=json.loads((root/"teacher-attack.json").read_text())
    prior=np.r_[parent["middle"],parent["extra_middle"],parent["end"],parent["extra_end"]]
    delta=np.asarray([tapered(r["good"])-tapered(r["bad"]) for r in pairs])
    dy=np.asarray([r["good_cp"]-r["bad_cp"] for r in pairs])
    best=float("inf")
    for importance in (.45,1.1,2.2):
        for ridge in (34,85):
            w=prior.copy()
            for _ in range(4):
                a=np.minimum(1.,220./np.maximum(1.,abs(y-xx@w)))
                b=importance*np.minimum(1.,180./np.maximum(1.,abs(dy-delta@w)))
                w=prior+np.linalg.solve(xx.T@(xx*a[:,None])+delta.T@(delta*b[:,None])+ridge*np.eye(xx.shape[1]),
                                        xx.T@(a*(y-xx@prior))+delta.T@(b*(dy-delta@prior)))
            loss=np.mean(abs(vy-vx@w))
            if loss<best:
                best=loss;accepted=w;params={"pair_weight":importance,"ridge":ridge}
    w=accepted;d=len(w)//2
    output={"version":3,"middle":w[:N].round(4).tolist(),"end":w[d:d+N].round(4).tolist(),
            "extra_middle":w[N:d].round(6).tolist(),"extra_end":w[d+N:].round(6).tolist(),
            "features":parent["features"],"training":{"source":"Stockfish-graded self-play positions and move pairs",
              "positions":len(y),"pairs":len(pairs),**params}}
    (root/"teacher-pairs.json").write_text(json.dumps(output,indent=2)+"\n")
    # Both the ordinary position holdout and the tactical pairs are untouched
    # until after freezing the new weights. Filter by parent and both children.
    tx,ty,st=dataset(root/"fresh-test-labelled.json.gz")
    keys={key(r["fen"]) for r in tr["rows"]+va["rows"]}
    keys.update(key(r[k]) for r in pairs for k in ("root","good","bad"))
    raw=build(q.stockfish,q.binary,te["rows"],q.jobs,90000)
    test=[r for r in raw if not {key(r[k]) for k in ("root","good","bad")}&keys]
    with gzip.open(root/"tactics-fresh-pairs.json.gz","wt") as f: json.dump(test,f)
    score=lambda a,b:(a@b)
    tl=np.asarray([tapered(r["good"])-tapered(r["bad"]) for r in test])
    dir_=np.sign([r["good_cp"]-r["bad_cp"] for r in test])
    original=json.loads((Path(__file__).resolve().parents[1]/"model/position.json").read_text())
    def pair_rate(f):
        return round(float(np.mean(f*dir_>0)),4)
    baseline=np.r_[original["middle"],original["end"]]
    report={"fresh_tactical_pairs":len(test),"split_overlap":0,
            "original_tactical_order":pair_rate(select(tl,N)@baseline),
            "teacher_attack_tactical_order":pair_rate(tl@prior),"teacher_pairs_tactical_order":pair_rate(tl@w),
            "teacher_pairs_fresh_positions":metrics(ty,tx@w,st),"train_pairs":len(pairs)}
    (root/"fresh-tactics-results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)
if __name__=="__main__":main()
