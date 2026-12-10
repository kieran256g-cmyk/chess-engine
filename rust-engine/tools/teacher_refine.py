"""Test a pair-trained model, plus a conservative fast version at equal clocks."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from teacher_arena import run,starts
from teacher_data import key
from teacher_fit import N,dataset,metrics,select
from teacher_pairs import tapered

ROOT=Path(__file__).resolve().parents[1]

def fast_variant(d):
    v1=json.loads((ROOT/"model/position.json").read_text())
    base=np.r_[v1["middle"],v1["end"]]
    tr,y,_=dataset(d/"training-labelled.json.gz");tr=select(tr,N)
    va,z,_=dataset(d/"validation-labelled.json.gz");va=select(va,N)
    with gzip.open(d/"tactics-training-pairs.json.gz","rt") as f:pairs=json.load(f)
    xy=select(np.asarray([tapered(r["good"])-tapered(r["bad"]) for r in pairs]),N)
    target=np.asarray([r["good_cp"]-r["bad_cp"] for r in pairs])
    best=float("inf")
    for ridge in (150,350,700):
        for pair_weight in (.9,1.9):
            # A conservative blend keeps the fast evaluation from drifting too far.
            orig=base.copy()
            for _ in range(4):
                a=np.minimum(1.,200./np.maximum(1.,np.abs(y-tr@orig)))
                b=pair_weight*np.minimum(1.,160./np.maximum(1.,np.abs(target-xy@orig)))
                delta=np.linalg.solve(tr.T@(tr*a[:,None])+xy.T@(xy*b[:,None])+ridge*np.eye(2*N),
                                      tr.T@(a*(y-tr@base))+xy.T@(b*(target-xy@base)))
                orig=base+np.clip(delta,-40.,40.)
            candidate=base+.65*(orig-base)
            loss=np.mean(abs(z-va@candidate))
            if loss<best:
                best=loss; w=candidate; params={"ridge":ridge,"pair_weight":pair_weight,"blend":.65}
    model={"version":1,"middle":w[:N].round(4).tolist(),"end":w[N:].round(4).tolist(),
            "training":{"source":"Stockfish 19 scored positions and tactical move pairs","positions":len(y),
                        "pairs":len(pairs),**params}}
    (d/"teacher-fast-pairs.json").write_text(json.dumps(model,indent=2)+"\n")
    tx,tz,stage=dataset(d/"fresh-test-labelled.json.gz")
    fresh=metrics(tz,select(tx,N)@w,stage)
    with gzip.open(d/"tactics-fresh-pairs.json.gz","rt") as f: test=json.load(f)
    tt=select(np.asarray([tapered(r["good"])-tapered(r["bad"]) for r in test]),N)
    signs=np.sign([r["good_cp"]-r["bad_cp"] for r in test])
    out={"fresh":fresh,"fresh_pair_accuracy":round(float(np.mean((tt@w)*signs>0)),4),"pairs":len(test)}
    (d/"fast-pair-results.json").write_text(json.dumps(out,indent=2)+"\n")
    print("Fast pair model",out,flush=True)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("binary",type=Path);a.add_argument("data",type=Path)
    a.add_argument("--jobs",type=int,default=8)
    p=a.parse_args()
    d=p.data.resolve()
    fast_variant(d)
    old_summary=json.loads((d/"arena-summary.json").read_text())
    current=old_summary["selected"]
    with gzip.open(d/"tactics-training-pairs.json.gz","rt") as f:
        forbidden={key(r[k]) for r in json.load(f) for k in ("root","good","bad")}
    used={r["id"] for file in d.glob("*-match.json") for r in json.loads(file.read_text()).get("starts",[])}
    roster=starts(d,20,785392,used)
    roster=[r for r in roster if key(r["fen"]) not in forbidden][:15]
    assert len(roster)>=14
    result=[]
    for challenger in ("teacher-pairs","teacher-fast-pairs"):
        (d/f"arena-{challenger}.json").write_text(json.dumps({"position_model":f"{challenger}.json"},indent=2)+"\n")
        result.append(run(str(p.binary.resolve()),d,(challenger,current),f"{challenger}-match",roster,p.jobs,55,170))
    passed=[r for r in result if r["completed"]>=16 and r["wins"]>r["losses"]]
    selected=current
    if passed:
        lead=max(passed,key=lambda r:r["points_pct"])["challenger"]
        other=next((r["challenger"] for r in passed if r["challenger"]!=lead),current)
        reserve=starts(d,17,1917538,used | {r["id"] for r in roster})
        reserve=[r for r in reserve if key(r["fen"]) not in forbidden][:12]
        if reserve:
            confirm=run(str(p.binary.resolve()),d,(lead,other),"refined-confirmation",reserve,p.jobs,55,180)
            result.append(confirm)
            if other==current:
                first=next(r for r in passed if r["challenger"]==lead)
                if first["wins"]+confirm["wins"]>first["losses"]+confirm["losses"]:selected=lead
            else:
                selected=other if confirm["losses"]>confirm["wins"] else lead
    out={"rounds":old_summary["matches"]+result,"selected":selected,
         "fresh_starts_overlap_with_training":0,"original_default_changed":False}
    (d/"final-summary.json").write_text(json.dumps(out,indent=2)+"\n")
    print("Final selected:",selected,flush=True)

if __name__=="__main__":main()
