"""Fine-tune the existing value head to rank forcing lines after the reply."""
import argparse
import json
from pathlib import Path
import random
import numpy as np
from teacher_data import load,key
from train_value_head import approx_table,matrix,pred,SIGN

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"accuracy-results"


def rows(stem):
    return load(OUT/f"{stem}.json.gz")["rows"]


def raw(xx,p):
    w,bias,out=p
    zs=xx@w+bias
    fs=(xx*SIGN)@w+bias
    acts=np.clip(zs,0,3)-np.clip(fs,0,3)
    return zs,fs,acts,acts@out


def grad(x,params,delta):
    w,bias,out=params
    z,f,acts,_=raw(x,params)
    tmp=delta[:,None]*out
    p=tmp*((z>0)&(z<3))
    m=tmp*((f>0)&(f<3))
    return [x.T@p-(x*SIGN).T@m,(p-m).sum(axis=0),acts.T@delta]


def score(block,params):
    return block[1]+np.round(pred(block[0],params))


def evaluate(block, pairs, params):
    x,y=score(block,params),block[3]
    pair_score=score(pairs[0],params)-score(pairs[1],params)
    target=pairs[0][3]-pairs[1][3]
    near=abs(y)<=150
    return dict(n=len(y),mae=float(np.mean(abs(x-y))),near_count=int(near.sum()),
                near_mae=float(np.mean(abs(x[near]-y[near]))),
                pair_count=len(target),pair_accuracy=float(np.mean(pair_score*target>0)),
                pair_gap_mae=float(np.mean(abs(pair_score-target))))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--width",type=int,choices=(16,24),default=16)
    args=ap.parse_args()
    suffix="-24" if args.width==24 else ""
    model=json.loads((ROOT/"model/neural-value-sound.json").read_text())
    assert model["gain"]==1 and model["rich"]
    orig=[np.asarray(model["weights"],dtype=np.float32).T,
          np.asarray(model["bias"],dtype=np.float32),np.asarray(model["output"],dtype=np.float32)]
    if args.width==24:
        # Append eight dormant outputs, preserving the incumbent's starting
        # prediction. Their randomly initialized hidden inputs can then learn.
        rng=np.random.default_rng(87420)
        orig[0]=np.c_[orig[0],rng.normal(0,.16,(32,8)).astype(np.float32)]
        orig[1]=np.r_[orig[1],np.full(8,.24,dtype=np.float32)]
        orig[2]=np.r_[orig[2],np.zeros(8,dtype=np.float32)]
    tab=approx_table(json.loads((ROOT/"model/teacher-quiet.json").read_text()))
    normal=rows("fresh-forcing-training"); p0=rows("forcing-pairs-training")
    games=sorted(set(r["game"] for r in p0))
    random.Random(12124116).shuffle(games)
    dev_games=set(games[:max(len(games)//3,5)])
    pp=lambda rs:tuple(matrix([r[k] for r in rs],tab) for k in ("good","bad"))
    train=pp([r for r in p0 if r["game"] not in dev_games])
    valid=pp([r for r in p0 if r["game"] in dev_games])
    development=matrix([r for r in normal if r["game"] in dev_games],tab)
    tr=[r for r in normal if r["game"] not in dev_games]
    tr.extend(rows("fresh-sound-training"))
    extra=load(ROOT/"teacher-results/quiet-training-leaves.json.gz")
    random.Random(29320).shuffle(extra);tr.extend(extra[:250])
    point=matrix(tr,tab)
    assert set(r["game"] for r in tr).isdisjoint(dev_games)
    baseline=evaluate(development,valid,orig)
    best=None
    for lrate in (.001,.003):
        for pair_weight in (.12,.3,.7):
            for anchor in (.12,.4):
                p=[x.copy() for x in orig];m=[np.zeros_like(x) for x in p];v=[np.zeros_like(x) for x in p]
                rng=np.random.default_rng(192734);step=0
                for epoch in range(1,21):
                    for ids in np.array_split(rng.permutation(len(point[0])),12):
                        step+=1
                        x,b,y=point[0][ids],point[1][ids],point[3][ids]
                        pred0=raw(x,p)[-1]
                        target=(y-b)/300.
                        dx=np.clip(pred0-target,-.6,.6)/len(ids)
                        dpts=grad(x,p,dx)
                        k=rng.integers(0,len(train[0][0]),max(12,len(ids)//2))
                        good,bad=([case[z][k] for z in (0,1,3)] for case in train)
                        diff=raw(good[0],p)[-1]-raw(bad[0],p)[-1]+(good[1]-bad[1])/300.
                        tgt=(good[2]-bad[2])/300.
                        dp=np.clip(diff-tgt,-.8,.8)*pair_weight/len(k)
                        ga=grad(good[0],p,dp);gb=grad(bad[0],p,-dp)
                        for j in range(3):
                            ds=p[j]-orig[j]
                            if args.width==24:
                                reg=ds.copy()
                                reg[...,16:]*=.20
                            else:
                                reg=ds
                            g=dpts[j]+ga[j]+gb[j]+anchor*reg
                            m[j]=.9*m[j]+.1*g
                            v[j]=.999*v[j]+.001*g*g
                            p[j]-=lrate*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
                    if epoch not in (5,10,15,20):continue
                    r=evaluate(development,valid,p)
                    objective=.55*r["mae"]+.35*r["near_mae"]+.15*r["pair_gap_mae"]-20*r["pair_accuracy"]
                    if best is None or objective<best[0]:
                        best=objective,[a.copy() for a in p],dict(anchor=anchor,learning_rate=lrate,pair_weight=pair_weight,epoch=epoch,width=args.width)
    _,n,recipe=best
    model.update(weights=n[0].T.round(7).tolist(),bias=n[1].round(7).tolist(),output=n[2].round(7).tolist())
    model["forcing_round"]=recipe
    (ROOT/f"model/neural-value-forcing{suffix}.json").write_text(json.dumps(model,indent=2)+"\n")
    cfg=json.loads((ROOT/"config.json").read_text());cfg["value_head"]=f"model/neural-value-forcing{suffix}.json"
    (ROOT/f"neural-value-forcing{suffix}.json").write_text(json.dumps(cfg,indent=2)+"\n")
    # Only inspect independent packs after all parameters are frozen.
    hold=rows("fresh-forcing-test");pair_hold=rows("forcing-pairs-test")
    train_keys={key(r["fen"]) for r in tr+normal}
    train_keys.update(key(r[k]["fen"]) for r in p0 for k in ("good","bad"))
    assert not(train_keys&{key(r["fen"]) for r in hold})
    assert not(train_keys&{key(r[k]["fen"]) for r in pair_hold for k in ("good","bad")})
    assert not ({r["game"] for r in hold+pair_hold}&set(r["game"] for r in tr+normal+p0))
    final=matrix(hold,tab);p_final=pp(pair_hold)
    report={"recipe":recipe,"training_static":len(tr),"training_pairs":len(train[0][0]),
            "development":{"incumbent":baseline,"candidate":evaluate(development,valid,n)},
            "fresh_test":{"incumbent":evaluate(final,p_final,orig),"candidate":evaluate(final,p_final,n)}}
    (OUT/f"forcing-round-results{suffix}.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)
if __name__=="__main__":
    main()
