"""Fit a cheap calibration layer, evaluated on an unseen game pack."""
import argparse
import json
from pathlib import Path
import numpy as np
from train_value_head import approx_table, extract, pred
from teacher_data import load, key
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "accuracy-results"
KNOTS = ((0, 100), (100, 300), (300, 650), (650, 1000))


def data(names, table, network):
    rows = [r for name in names for r in load(OUT/f"{name}.json.gz")["rows"]]
    x, basic, phase = map(np.asarray, zip(*(extract(r["fen"], table) for r in rows)))
    score = basic + np.round(pred(x, network, 1.))
    return (x, score, phase/24, np.array([r["cp"] for r in rows]), rows)


def features(d, mode):
    x, score, phase, y, rows = d
    parts = [np.sign(score)*np.clip((abs(score)-a)/(b-a), 0., 1.) for a,b in KNOTS]
    base = np.stack(parts, axis=-1)
    features = [base*(1-phase)[:,None], base*phase[:,None]]
    if mode:
        features.append(np.stack([x[:,1]*(1-phase), x[:,1]*phase], axis=-1))
    return np.concatenate(features, axis=1)


def gating(d, cut):
    if cut is None:
        return 1.
    material = abs(d[0][:, 27:] @ np.array([400., 960., 990., 1000., 900.]))
    return np.clip((cut-abs(d[1]))/(cut*.75),0.,1.) * np.clip(1.-material/(cut*1.6),0.,1.)


def eval_(d, gain):
    y = d[3]
    old = abs(y-d[1])
    new = abs(y-d[1]-np.round(np.clip(gain,-160,160)))
    sel = abs(y)<=150
    return {"positions":len(y), "near_equal":int(sum(sel)),
            "all":[float(old.mean()),float(new.mean())],
            "near":[float(old[sel].mean()),float(new[sel].mean())]}


def train(gated):
    pos = json.loads((ROOT/"model/teacher-quiet.json").read_text())
    model = json.loads((ROOT/"model/neural-value-sound.json").read_text())
    nn = [np.asarray(model["weights"], dtype=np.float32).T,
          np.asarray(model["bias"],dtype=np.float32),np.asarray(model["output"],dtype=np.float32)]
    assert model["gain"] == 1.
    tab = approx_table(pos)
    tr = data(["fresh","fresh-balanced","fresh-sound"], tab, nn)
    dv = data(["fresh-sound-final"],tab,nn)
    best=(1e9,None,None)
    for mode in (0,1):
        x=features(tr,mode)
        xx=features(dv,mode)
        residual=np.asarray(tr[3]-tr[1],dtype=np.float32)
        for ridge in (1,5,20,100,300):
            for equal in (1.,2.,4.,8.):
                s=np.where(abs(tr[3])<=150,equal,1.)
                w=np.zeros(x.shape[1])
                for _ in range(10):
                    uw=s*np.minimum(1.,85./np.maximum(1,abs(x@w-residual)))
                    w=np.linalg.solve(x.T@(x*uw[:,None])+ridge*np.eye(len(w)), x.T@(uw*residual))
                for factor in (.3,.6,1.):
                    rep=eval_(dv,xx@(factor*w))
                    obj=rep["all"][1]*.5 + rep["near"][1]*.5
                    if obj<best[0] and rep["near"][1]<=rep["near"][0]:
                        best=obj,mode,factor*w
    _,mode,w=best
    assert w is not None
    cut = None
    if gated:
        broad = data(["fresh","fresh-balanced"],tab,nn)
        choices = []
        for c in (100.,125.,150.,175.,200.,225.,250.):
            b = eval_(broad,(features(broad,mode)@w)*gating(broad,c))
            v = eval_(dv,(features(dv,mode)@w)*gating(dv,c))
            if b["all"][1] <= b["all"][0]+0.75 and v["all"][1] <= v["all"][0]:
                choices.append((v["all"][1]+v["near"][1],c))
        cut=min(choices)[1]
        model["calibration_gate"]=cut
    tag="calibration-gated" if gated else "calibration"
    prof="neural-value-calibrated-gated" if gated else "neural-value-calibrated"
    hold="fresh-calibration-balance" if gated else "fresh-calibration"
    model["calibration"] = [round(float(t),5) for t in w]+([0.]*2 if mode==0 else [])
    (ROOT/f"model/{prof}.json").write_text(json.dumps(model,indent=2)+"\n")
    cfg=json.loads((ROOT/"config.json").read_text())
    cfg["value_head"]=f"model/{prof}.json"
    (ROOT/f"{prof}.json").write_text(json.dumps(cfg,indent=2)+"\n")
    test=data([hold],tab,nn)
    assert not ({key(r["fen"]) for r in test[4]} & {key(r["fen"]) for r in tr[4]+dv[4]})
    result={"development":eval_(dv,(features(dv,mode)@w)*gating(dv,cut)),"test":eval_(test,(features(test,mode)@w)*gating(test,cut)),
            "weights":model["calibration"],"test_seed":load(OUT/f"{hold}.json.gz")["seed"]}
    (OUT/f"{tag}-results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gated",action="store_true")
    train(parser.parse_args().gated)
