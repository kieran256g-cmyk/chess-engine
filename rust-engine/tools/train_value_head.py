"""Fit a small symmetric nonlinear value residual; select on development only."""
import argparse
import json
import random
from pathlib import Path

import chess
import numpy as np
from selfplay_fit import features, N
from teacher_fit import attack_features
from teacher_data import load, key

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "accuracy-results"
SCALES = np.array([400,1,1,4,3,4,40,4,2,2,3,1,3,
                   3,12,2,3,15,15,6,6,4,4,4,2,1,6,4,3,3,2,1], dtype=np.float32)
SIGN = np.array([1 if i == 2 else -1 for i in range(32)], dtype=np.float32)


def approx_table(base):
    p = np.arange(25)[:, None] / 24
    table = np.asarray(base["middle"]) * p + np.asarray(base["end"]) * (1 - p)
    return np.sign(table) * np.floor(abs(table) + .5)


def extract(fen, table):
    board = chess.Board(fen)
    phase, vec = features(board)
    base = vec[:N] @ table[phase]
    mat = [len(board.pieces(p, True))-len(board.pieces(p, False)) for p in range(1,6)]
    x = np.r_[base, (1 if board.turn else -1), (phase-12)/12, vec[N:],
              attack_features(board), mat]
    return np.clip(np.asarray(x,dtype=np.float32)/SCALES,-4,4), base, phase


def matrix(rows, table):
    xx, b, phase = map(np.array, zip(*(extract(r["fen"], table) for r in rows)))
    y = np.array([r["cp"] for r in rows], dtype=np.float32)
    return xx, b, phase, y


def pred(xx, params, gain=1.):
    w, bias, out = params
    return np.clip(gain * ((np.clip(xx@w+bias,0,3)-np.clip((xx*SIGN)@w+bias,0,3))@out)
                   *300,-360,360)


def error(block, out, mask=None):
    _, b, _, y = block
    if mask is None:mask=np.ones(len(y),dtype=bool)
    return float(np.mean(abs(b[mask]+out[mask]-y[mask])))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-holdout", action="store_true")
    ap.add_argument("--balanced", action="store_true", help="Protect neutral positions on development")
    ap.add_argument("--holdout", default="fresh.json.gz")
    ap.add_argument("--sound",action="store_true",help="Fit on an additional sound-play game split")
    args=ap.parse_args()
    stem="neural-value-sound" if args.sound else "neural-value-balanced" if args.balanced else "neural-value"
    d=ROOT/"teacher-results"
    tr,va,hist=[load(d/f"{name}-labelled.json.gz")["rows"] for name in ("training","validation","fresh-test")]
    quiet=load(d/"quiet-training-leaves.json.gz")
    unique={}
    for r in tr+quiet:unique[key(r["fen"])]=r
    assert not (set(unique) & {key(r["fen"]) for r in va+hist})
    sound_dev=[]
    if args.sound:
        sound=load(OUT/"fresh-sound-training.json.gz")["rows"]
        ids=sorted({r["game"] for r in sound})
        random.Random(476671).shuffle(ids)
        develop=set(ids[:max(8,len(ids)//4)])
        sound_dev=[r for r in sound if r["game"] in develop]
        for r in sound:
            if r["game"] not in develop:
                k=key(r["fen"])
                assert k not in unique
                unique[k]={**r,"sound":True}
    rows=list(unique.values())
    base=json.loads((ROOT/"model/teacher-quiet.json").read_text())
    table=approx_table(base)
    train=matrix(rows,table)
    dev=matrix(va,table)
    sv=matrix(sound_dev,table) if args.sound else None
    choose=(float("inf"),None)
    for rich in (False,True):
        axes=np.ones(32,dtype=np.float32)
        if not rich:axes[13:27]=0
        x,b,_,y=train
        x=x*axes
        xm=x*SIGN
        dx=dev[0]*axes
        for width in (8,16):
            for penalty in (0.002,0.012):
                regimes=((1.,1.,1.),(2.3,1.,1.))
                if args.balanced:regimes=((2.3,3.,1.),(2.3,7.,1.),(1.4,12.,1.),(4.,14.,1.))
                if args.sound:regimes=((1.8,1.,4.),(2.3,1.4,8.),(2.3,2.,14.),(3.,3.5,24.))
                for quiet_boost, near_weight, sound_weight in regimes:
                    weights=np.array([sound_weight if "sound" in r else (quiet_boost if "source" in r else 1.) for r in rows],dtype=np.float32)
                    if args.sound:weights/=weights.mean()
                    weights*=np.where(abs(y)<=150,near_weight,np.where(abs(y)<=260,np.sqrt(near_weight),1.)).astype(np.float32)
                    rng=np.random.default_rng(305057+width)
                    params=[rng.normal(0,.22,(32,width)).astype(np.float32),
                            np.full(width,.25,dtype=np.float32),
                            rng.normal(0,.05,width).astype(np.float32)]
                    mom=[np.zeros_like(a) for a in params]
                    var=[np.zeros_like(a) for a in params]
                    goal=np.clip((y-b)/300,-3,3).astype(np.float32)
                    step=0
                    for epoch in range(1,49):
                        for ids in np.array_split(rng.permutation(len(y)),24):
                            step+=1
                            w,bias,out=params
                            plus=x[ids]@w+bias
                            minus=xm[ids]@w+bias
                            z=np.clip(plus,0,3)-np.clip(minus,0,3)
                            est=z@out
                            diff=np.clip(est-goal[ids],-.5,.5)*weights[ids]/len(ids)
                            tmp=diff[:,None]*out
                            gp=tmp*((plus>0)&(plus<3))
                            gm=tmp*((minus>0)&(minus<3))
                            gradients=[x[ids].T@gp-xm[ids].T@gm+penalty*w,
                                       np.sum(gp-gm,axis=0),
                                       z.T@diff+penalty*out]
                            for j,g in enumerate(gradients):
                                mom[j]=.9*mom[j]+.1*g
                                var[j]=.999*var[j]+.001*g*g
                                params[j]-=.008*(mom[j]/(1-.9**step))/(np.sqrt(var[j]/(1-.999**step))+1e-8)
                        if epoch not in (8,16,28,48):continue
                        for gain in (.25,.5,.75,1.):
                            est=pred(dx,params,gain)
                            near=abs(dev[3])<=150
                            e=error(dev,est)*.75+error(dev,est,near)*.25
                            if args.balanced:
                                # Protect quiet/equal positions; apply only development constraints.
                                if error(dev,est,near)>error(dev,np.zeros(len(near)),near):continue
                                e=error(dev,est)*.50+error(dev,est,near)*.50
                            if sv is not None:
                                sound_error=error(sv,pred(sv[0]*axes,params,gain))
                                if sound_error > error(sv,np.zeros(len(sv[3]))):continue
                                e=.70*sound_error+.30*error(dev,est)
                            if e<choose[0]:
                                keep=[p.copy() for p in params]
                                keep[0]*=axes[:,None]
                                choose=e,(rich,width,penalty,quiet_boost,near_weight,sound_weight,epoch,gain,keep)
    _,(rich,width,reg,q,nw,sw,epoch,gain,params)=choose
    w,bias,out=params
    model={"version":1,"rich":rich,"weights":w.T.round(7).tolist(),"bias":bias.round(7).tolist(),
           "output":out.round(7).tolist(),"gain":gain,
           "training":{"phase":"tapered base; colour-symmetric clipped ReLU residual",
                       "positions":len(rows),"teacher":"Stockfish 19 offline",
                       "width":width,"penalty":reg,"quiet_leaf_weight":q,"near_equal_weight":nw,"sound_sample_weight":sw,"epoch":epoch}}
    cfg=json.loads((ROOT/"classic-value.json").read_text())
    cfg["value_head"]=f"model/{stem}.json"
    (ROOT/f"model/{stem}.json").write_text(json.dumps(model,indent=2)+"\n")
    (ROOT/f"{stem}.json").write_text(json.dumps(cfg,indent=2)+"\n")
    # The weights are fixed before either historical or newly-generated test is read.
    report={"architecture":model["training"],"rich":rich,"gain":gain}
    tests=[("validation",dev),("historical",matrix(hist,table))]
    if sv is not None:tests.append(("sound_development",sv))
    if not args.no_holdout:
        hold=load(OUT/args.holdout)
        assert not ({key(r["fen"]) for r in hold["rows"]}&(set(unique)|{key(r["fen"]) for r in va+hist}))
        tests.append(("fresh",matrix(hold["rows"],table)))
        report["fresh_hash"]=hold["fresh_hash"]
    for name, case in tests:
        x,b,ph,y=case
        new=np.round(pred(x,params,gain))
        near=abs(y)<=150
        rm=lambda val:round(float(val),2)
        report[name]={"positions":len(y),"baseline_mae_cp":rm(error(case,np.zeros(len(y)))),
                      "new_mae_cp":rm(error(case,new)),
                      "near_equal_count":int(sum(near)),
                      "near_equal_mae_cp":[rm(error(case,a,near)) for a in (np.zeros(len(y)),new)],
                      "mean_absolute_delta_cp":rm(np.mean(abs(new)))}
    OUT.mkdir(exist_ok=True)
    (OUT/("sound-results.json" if args.sound else ("balanced-results.json" if args.balanced else "neural-results.json"))).write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)


if __name__=="__main__":
    main()
