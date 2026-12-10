"""Learn a bounded static tactical correction without doing a search at runtime."""
import argparse
import gzip
import json
from pathlib import Path
import random

import chess
import numpy as np

from selfplay_fit import N, features

ROOT=Path(__file__).resolve().parents[1]
NAMES=("king_pins","king_pinned_value","queen_pins","queen_pinned_value",
       "queen_attacked","knight_fork_squares","queen_on_king_ray","potential_queen_pin","king_attackers")

def rook(s,occ):
    return chess.BB_RANK_ATTACKS[s][chess.BB_RANK_MASKS[s]&occ] | chess.BB_FILE_ATTACKS[s][chess.BB_FILE_MASKS[s]&occ]
def bishop(s,occ):
    return chess.BB_DIAG_ATTACKS[s][chess.BB_DIAG_MASKS[s]&occ]

def exposure(b,color):
    own=b.occupied_co[color]; they=b.occupied_co[not color];occ=b.occupied
    q=b.queens&own;eq=b.queens&they
    eb=b.bishops&they|eq;er=b.rooks&they|eq;en=b.knights&they;ep=b.pawns&they
    k=b.king(color)
    a=np.zeros(len(NAMES))
    def pins(target):
        front=0
        for s in chess.scan_forward(bishop(target,0)&eb|rook(target,0)&er):
            z=chess.between(s,target)&occ
            if z.bit_count()==1 and z&own:front|=z
        return front.bit_count(),sum((b.pieces_mask(p,color)&front).bit_count()*v
                                    for p,v in zip(chess.PIECE_TYPES,(1,3,3,5,9,0)))
    a[0],a[1]=pins(k)
    diagonal=bishop(k,occ);straight=rook(k,occ)
    qr=0
    for s in chess.scan_forward(eq):qr|=rook(s,occ)|bishop(s,occ)
    def latent(t):
        settled=0
        for attack in (rook,bishop):
            first=attack(t,occ)
            for front in chess.scan_forward(first&own):
                settled|=attack(t,occ ^ chess.BB_SQUARES[front]) &~first &~occ &qr
        return settled
    land=0;potential=0
    for t in chess.scan_forward(q):
        n,v=pins(t);a[2]+=n;a[3]+=v
        hits=(bishop(t,occ)&eb)|(rook(t,occ)&er)|(chess.BB_KNIGHT_ATTACKS[t]&en)|(chess.BB_PAWN_ATTACKS[color][t]&ep)
        a[4]+=hits.bit_count()
        if diagonal&chess.BB_SQUARES[t] and eb or straight&chess.BB_SQUARES[t] and er:a[6]+=1
        land|=chess.BB_KNIGHT_ATTACKS[t]
        if qr:potential|=latent(t)
    for t in chess.scan_forward(b.rooks&own):land|=chess.BB_KNIGHT_ATTACKS[t]
    reach=0
    for s in chess.scan_forward(en):reach|=chess.BB_KNIGHT_ATTACKS[s]
    a[5]=(reach&chess.BB_KNIGHT_ATTACKS[k]&land&~they).bit_count()
    if qr:potential|=latent(k)
    a[7]=min(6,potential.bit_count())
    a[8]=((diagonal&eb)|(straight&er)|(chess.BB_KNIGHT_ATTACKS[k]&en)|(chess.BB_PAWN_ATTACKS[color][k]&ep)).bit_count()
    return a

def vector(fen,core):
    b=chess.Board(fen);phase,x=features(b);q=phase/24
    base=(np.array(core["middle"])*q+np.array(core["end"])*(1-q))@x[:N]
    v=exposure(b,True)-exposure(b,False)
    return np.r_[v*q,v*(1-q)],base

def gzip_json(file):
    with gzip.open(file,"rt") as f:return json.load(f)

def points(rows,core):
    xs=[];ys=[];bs=[]
    for r in rows:
        x,base=vector(r["fen"],core);xs.append(x);ys.append(r["cp"]);bs.append(base)
    return np.array(xs),np.array(ys),np.array(bs)

def paired(rows,core):
    x=[];y=[];base=[];raw=[]
    for r in rows:
        a,ab=vector(r["good"],core);b,bb=vector(r["bad"],core)
        x.append(a-b);y.append(r["good_cp"]-r["bad_cp"]);base.append(ab-bb);raw.append((a,b))
    return np.array(x),np.array(y),np.array(base),np.array(raw)

def choice(data,w,cap):
    _,truth,base,raw=data
    margin=base+np.clip(raw[:,0]@w,-cap,cap)-np.clip(raw[:,1]@w,-cap,cap)
    return float(np.mean(np.sign(truth)*margin>0)),float(np.mean(abs(truth-margin)))

def point(data,w,cap):
    x,y,b=data
    return float(np.mean(np.abs(y-b-np.clip(x@w,-cap,cap))))

def fit(tr,pr,dev,pdev):
    x,y,b=tr;px,py,pb,_=pr
    prior=np.tile(np.array([-9.,-8.,-8.,-7.,-24.,-16.,-4.,-12.,-16.]),2)
    lowest=None
    for emphasis in (1.0,3.0,7.0):
        for ridge in (30,105,280):
            w=prior.copy()
            for _ in range(5):
                a=np.minimum(1.,200./np.maximum(1,abs(y-b-x@w)))
                z=emphasis*np.minimum(1.,165./np.maximum(1,abs(py-pb-px@w)))
                matrix=x.T@(x*a[:,None])+px.T@(px*z[:,None])+ridge*np.eye(x.shape[1])
                rhs=x.T@(a*(y-b))+px.T@(z*(py-pb))+ridge*prior
                # A danger feature must not reward the side exposed to it.
                # Solve the bounded quadratic rather than clipping an
                # unconstrained fit after it has compensated elsewhere.
                for _ in range(55):
                    prev=w.copy()
                    for j in range(len(w)):
                        w[j]=np.clip(w[j]+(rhs[j]-matrix[j]@w)/matrix[j,j],-100.,0.)
                    if np.max(abs(prev-w))<1e-5:break
            for cap in (110,150,190):
                win,err=choice(pdev,w,cap)
                m=point(dev,w,cap)
                objective=m+.30*err-110*win
                if lowest is None or objective<lowest[0]:
                    lowest=(objective,w,cap,emphasis,ridge)
    return lowest[1:]

def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("data",type=Path);arg.add_argument("model",type=Path)
    arg.add_argument("--out",type=Path,default=ROOT/"model/threat-eval.json")
    a=arg.parse_args()
    core=json.loads(a.model.read_text())
    data=a.data
    known=gzip_json(data/"tactics-training-pairs.json.gz")
    ids=sorted({r["game"] for r in known})
    random.Random(16821).shuffle(ids)
    dev_ids=set(ids[:max(1,len(ids)//5)])
    groups=[[r for r in known if (r["game"] in dev_ids)==flag] for flag in (False,True)]
    tr=[x for x in gzip_json(data/"training-labelled.json.gz")["rows"] if x["game"] not in dev_ids]
    tr.extend(x for x in gzip_json(data/"quiet-training-leaves.json.gz") if x["game"] not in dev_ids)
    va=gzip_json(data/"validation-labelled.json.gz")["rows"]
    dev=points(va,core);train=points(tr,core)
    tpair,vpair=[paired(x,core) for x in groups]
    w,cap,emphasis,ridge=fit(train,tpair,dev,vpair)
    model={"version":1,"cap":cap,"features":NAMES,
        "middle":w[:len(NAMES)].round(6).tolist(),"end":w[len(NAMES):].round(6).tolist(),
        "training":{"positions":len(tr),"pairs":len(groups[0]),"development_pairs":len(groups[1]),
                    "pair_weight":emphasis,"ridge":ridge,"labels":"offline Stockfish 19",
                    "danger_coefficients_nonpositive":True}}
    a.out.write_text(json.dumps(model,indent=2)+"\n")
    fs=points(gzip_json(data/"fresh-test-labelled.json.gz")["rows"],core)
    pairs=paired(gzip_json(data/"tactics-fresh-pairs.json.gz"),core)
    z=np.zeros(len(w))
    report={"points":len(fs[0]),"pairs":len(pairs[0]),"base_mae":round(point(fs,z,cap),2),
            "threat_mae":round(point(fs,w,cap),2),
            "base_pair_fraction":round(choice(pairs,z,cap)[0],4),
            "threat_pair_fraction":round(choice(pairs,w,cap)[0],4),
            "base_pair_mae":round(choice(pairs,z,cap)[1],2),
            "threat_pair_mae":round(choice(pairs,w,cap)[1],2)}
    print(model);print(report)
    return report

if __name__=="__main__":
    report=main()
    (ROOT/"threat-eval-results").mkdir(exist_ok=True)
    (ROOT/"threat-eval-results/training.json").write_text(json.dumps(report,indent=2)+"\n")
