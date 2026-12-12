"""Fit a separate tactical exposure correction atop the forcing evaluator."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import tempfile

import chess
import chess.engine
import numpy as np

from teacher_data import key, load
from train_value_head import approx_table, matrix, pred
from train_threat_eval import exposure, NAMES
from train_search_reward import grade_worker, stats, paired_bootstrap, save_json
from train_refutation_round import sample

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"accuracy-results"


def encode(rows,table,network):
    inputs,base,phase,y=matrix(rows,table)
    incumbent=base+np.round(pred(inputs,network))
    board=[chess.Board(r["fen"]) for r in rows]
    x=np.asarray([exposure(b,True)-exposure(b,False) for b in board])
    q=(phase/24)[:,None]
    return np.c_[x*q,x*(1-q)],y-incumbent


def fit(point,pairs,emphasis,ridge):
    x,y=point
    z,t=pairs
    w=np.zeros(x.shape[1])
    for _ in range(5):
        a=np.minimum(1,135/np.maximum(1,abs(y-x@w)))
        b=emphasis*np.minimum(1,115/np.maximum(1,abs(t-z@w)))
        mat=x.T@(x*a[:,None])+z.T@(z*b[:,None])+ridge*np.eye(len(w))
        rhs=x.T@(a*y)+z.T@(b*t)
        # Treat exposure as risk rather than rewarding a pin or an exposed king.
        for _ in range(45):
            prev=w.copy()
            for i in range(len(w)):
                w[i]=np.clip(w[i]+(rhs[i]-mat[i]@w)/mat[i,i],-60,0)
            if np.max(abs(prev-w))<.001:break
    return w


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stockfish")
    p.add_argument("engine",type=Path)
    p.add_argument("--jobs",type=int,default=6)
    a=p.parse_args()
    fetch=lambda n:load(DATA/f"{n}.json.gz")["rows"]
    fresh=fetch("fresh-refutation-threat-test")
    dev=fetch("fresh-refutation-dev")
    assert {r["game"] for r in fresh}.isdisjoint(r["game"] for r in dev)
    forbidden={key(r["fen"]) for r in fresh+dev}
    forbidden_ids={r["game"] for r in fresh+dev}
    pairs=[r for r in fetch("refutation-training-pairs") if r["game"] not in forbidden_ids
           and all(key(r[k]["fen"]) not in forbidden for k in ("good","bad"))]
    train=[r for r in fetch("fresh-forcing-training")+fetch("fresh-disagreement-training")
           if r["game"] not in forbidden_ids and key(r["fen"]) not in forbidden]
    m=json.loads((ROOT/"model/neural-value-forcing.json").read_text())
    nn=[np.asarray(m["weights"],dtype=np.float32).T,np.asarray(m["bias"],dtype=np.float32),
        np.asarray(m["output"],dtype=np.float32)]
    tab=approx_table(json.loads((ROOT/"model/teacher-quiet.json").read_text()))
    pt=encode(train,tab,nn)
    good=encode([r["good"] for r in pairs],tab,nn)
    bad=encode([r["bad"] for r in pairs],tab,nn)
    diffs=(good[0]-bad[0],good[1]-bad[1])
    old=json.loads((ROOT/"config.json").read_text())
    base=old.copy();base.pop("opening_book",None);base.pop("mate_detector",None)
    for k in ("position_model","value_head"):base[k]=str(ROOT/base[k])
    guard_data=next(r for r in json.loads((ROOT/"next-results/native-only-loss.json").read_text())["critical_moves"] if r["move"]==29)
    guard=chess.Board(guard_data["fen"])
    binary=str(a.engine.resolve())
    weights={};profiles={};moves={}
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        def cfg(name,model=None):
            path=tmp/(name+".json")
            c=base.copy()
            if model is not None:
                f=tmp/(name+"-weights.json");save_json(f,model)
                c["threat_eval"]=str(f)
            save_json(path,c);profiles[name]=str(path)
            return str(path)
        cfg("incumbent")
        for i,(weight,ridge) in enumerate(((.5,500),(1.,600),(2.3,500),(3.,1300)),1):
            trial=fit(pt,diffs,weight,ridge)
            for shrink,cap in ((1.,90),(.40,55)):
                name=f"threat{i}_{int(shrink*100)}"
                w=trial*shrink
                model={"version":1,"cap":cap,"features":NAMES,"middle":w[:9].round(6).tolist(),
                       "end":w[9:].round(6).tolist(),"fit":{"pair_weight":weight,"ridge":ridge,"shrink":shrink}}
                config=cfg(name,model)
                with chess.engine.SimpleEngine.popen_uci([binary,"--config",config]) as e:
                    move=guard.san(e.play(guard,chess.engine.Limit(depth=6)).move)
                moves[name]=move
                if move=="Bd4":
                    weights[name]=model
                    break
                profiles.pop(name,None)
        report={"pairs":len(pairs),"guard_moves":moves,"selected":"incumbent","promote":False}
        print("Tactical-head regression screen",moves,flush=True)
        if len(profiles)==1:
            save_json(DATA/"refutation-threat-results.json",report)
            return
        def grade(profiles,rows,depth,nodes):
            with ProcessPoolExecutor(a.jobs) as pool:
                return [r for batch in pool.map(grade_worker,[(binary,a.stockfish,profiles,rows[j::a.jobs],depth,nodes)
                                                    for j in range(a.jobs)]) for r in batch]
        tune=grade(profiles,sample(dev,74,561338),5,30000)
        s=stats(tune)
        winner=min(s,key=lambda n:(s[n]["objective"],n!="incumbent"))
        report.update({"selected":winner,"development":s})
        print("Development",s,"selected",winner,flush=True)
        if winner=="incumbent":
            save_json(DATA/"refutation-threat-results.json",report)
            return
        save_json(ROOT/"model/threat-refutations.json",weights[winner])
        save_json(ROOT/"neural-value-refutation-threat.json",old|{"threat_eval":"model/threat-refutations.json"})
        final=grade({k:profiles[k] for k in ("incumbent",winner)},sample(fresh,107,723359),6,48000)
        ss=stats(final)
        ci=paired_bootstrap(final,"incumbent",winner)
        passed=(ci[0]>0 and ss[winner]["objective"]<ss["incumbent"]["objective"]
                and ss[winner]["big_misses_150cp"]<=ss["incumbent"]["big_misses_150cp"])
        report.update({"fresh":ss,"interval_cp95":ci,"moves":final,"promote":passed})
        save_json(DATA/"refutation-threat-results.json",report)
        print("Fresh:",ss,"CI",ci,"move gate",passed,flush=True)


if __name__=="__main__":
    main()
