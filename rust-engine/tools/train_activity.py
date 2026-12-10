"""Fit bounded activity and mating-pressure heads without runtime search."""
import argparse,gzip,json,random
from pathlib import Path
import chess
import numpy as np
from selfplay_fit import features,N

ROOT=Path(__file__).resolve().parents[1]
A=0x0101010101010101
H=0x8080808080808080
NAMES=("knight_mobility","bishop_mobility","rook_mobility","queen_mobility",
       "trapped_knight","trapped_bishop","trapped_rook","trapped_queen",
       "attacked_king_ring","king_ring_participants","few_escapes_multiple_attackers",
       "minor_heavy_coordination","double_covered_flights","supported_checks")
D=len(NAMES)
def pawn_map(p,color):
    return (((p&~A)<<7)|((p&~H)<<9))&chess.BB_ALL if color else (p&~A)>>9|(p&~H)>>7

def activity(b,c):
    ours=b.occupied_co[c];theirs=b.occupied_co[not c]
    own_pawns=b.pawns&ours
    hostile=pawn_map(b.pawns&theirs,not c)
    k=b.king(not c)
    kbit=chess.BB_SQUARES[k];ring=chess.BB_KING_ATTACKS[k]
    pawn=pawn_map(own_pawns,c);own_king=chess.BB_KING_ATTACKS[b.king(c)]
    union=pawn|own_king;double=pawn&own_king
    checking=chess.BB_PAWN_ATTACKS[not c][k]&own_pawns
    participants=int(bool(pawn&ring));minor=heavy=0
    x=np.zeros(D)
    for j,p in enumerate((2,3,4,5)):
        for s in b.pieces(p,c):
            mask=b.attacks_mask(s)
            safe=(mask&~ours&~hostile).bit_count()
            x[j]+=safe;x[j+4]+=safe<(3,3,4,5)[j]
            double|=union&mask;union|=mask
            if mask&kbit:checking|=chess.BB_SQUARES[s]
            if mask&ring:
                participants+=1
                if j<2:minor+=1
                else:heavy+=1
    escape=(ring&~theirs&~union).bit_count()
    x[8]=(ring&union).bit_count()
    x[9]=participants
    x[10]=max(0,3-escape)*min(5,max(0,participants-1))
    x[11]=minor*heavy
    x[12]=(ring&double&~theirs).bit_count()
    x[13]=(checking&union).bit_count()
    return x

def vector(f,base):
    b=chess.Board(f);phase,x=features(b);q=phase/24.
    prior=(np.array(base["middle"])*q+np.array(base["end"])*(1-q))@x[:N]
    v=activity(b,True)-activity(b,False)
    return np.r_[v*q,v*(1-q)],prior

def load(p):
    with gzip.open(p,'rt') as f:return json.load(f)

def point_rows(rows,core):
    a,y,b=[],[],[]
    for r in rows:
        x,p=vector(r["fen"],core);a.append(x);y.append(r["cp"]);b.append(p)
    return np.array(a),np.array(y),np.array(b)

def pair_rows(rows,core):
    a,y,b,raw=[],[],[],[]
    for r in rows:
        x,p=vector(r["good"],core);w,q=vector(r["bad"],core)
        a.append(x-w);y.append(r["good_cp"]-r["bad_cp"]);b.append(p-q);raw.append((x,w))
    return np.array(a),np.array(y),np.array(b),np.array(raw)

def metrics(p,pr,w,cap):
    x,y,b=p
    _,dy,db,raw=pr
    point_loss=float(np.mean(abs(y-b-np.clip(x@w,-cap,cap))))
    pred=db+np.clip(raw[:,0]@w,-cap,cap)-np.clip(raw[:,1]@w,-cap,cap)
    return dict(point_mae=round(point_loss,3),pair_accuracy=round(float(np.mean(pred*np.sign(dy)>0)),4),
                pair_mae=round(float(np.mean(abs(pred-dy))),3))

def fit(train,trpairs,dev,devpairs,do_net):
    x,y,b=train;tx,ty,tb,_=trpairs
    prior=np.tile([1.5,1.5,1.2,0.5,-8,-6,-5,-4,2,3,8,5,2,6],2)
    lo=np.tile([0]*4+[-45]*4+[0]*6,2).astype(float)
    hi=np.tile([18]*4+[0]*4+[34]*6,2).astype(float)
    if not do_net:
        for a in (prior,lo,hi): a[8:D]=0;a[D+8:]=0
    lowest=float("inf")
    for factor in (.5,1.5,3.):
        for rho in (45,150):
            w=prior.copy()
            for _ in range(4):
                a=np.minimum(1,200/np.maximum(1,abs(y-b-x@w)))
                z=factor*np.minimum(1,160/np.maximum(1,abs(ty-tb-tx@w)))
                lhs=x.T@(x*a[:,None])+tx.T@(tx*z[:,None])+rho*np.eye(2*D)
                rhs=x.T@(a*(y-b))+tx.T@(z*(ty-tb))+rho*prior
                for _ in range(50):
                    for j in range(2*D):
                        w[j]=np.clip(w[j]+(rhs[j]-lhs[j]@w)/lhs[j,j],lo[j],hi[j])
            for cap in (100,145):
                m=metrics(dev,devpairs,w,cap)
                obj=m["point_mae"]+.3*m["pair_mae"]-75*m["pair_accuracy"]
                if obj<lowest:
                    lowest=obj;best=w.copy();params={"cap":cap,"ridge":rho,"pair_weight":factor}
    return best,params

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("data",type=Path)
    a.add_argument("out",type=Path)
    q=a.parse_args();d=q.data
    core=json.loads((ROOT/"model/teacher-quiet.json").read_text())
    pairs=load(d/"tactics-training-pairs.json.gz")
    gids=sorted({r["game"] for r in pairs});random.Random(53182).shuffle(gids)
    val_ids=set(gids[:max(1,len(gids)//5)])
    full=load(d/"training-labelled.json.gz")["rows"]+load(d/"quiet-training-leaves.json.gz")
    tr=point_rows([r for r in full if r["game"] not in val_ids],core)
    va=point_rows(load(d/"validation-labelled.json.gz")["rows"],core)
    trp=pair_rows([r for r in pairs if r["game"] not in val_ids],core)
    vap=pair_rows([r for r in pairs if r["game"] in val_ids],core)
    models={}
    for name,do_net in (("activity-head",False),("activity-net-head",True)):
        w,params=fit(tr,trp,va,vap,do_net)
        data={"version":1,"cap":params["cap"],"features":NAMES,"middle":w[:D].round(6).tolist(),"end":w[D:].round(6).tolist(),
              "training":{"positions":len(tr[0]),"pairs":len(trp[0]),"teacher":"Stockfish 19 offline",
                          "mate_nets":do_net,**params}}
        (ROOT/f"model/{name}.json").write_text(json.dumps(data,indent=2)+"\n")
        models[name]=(w,params["cap"])
        print(name,data,flush=True)
    fresh=point_rows(load(d/"fresh-test-labelled.json.gz")["rows"],core)
    freshp=pair_rows(load(d/"tactics-fresh-pairs.json.gz"),core)
    report={"fresh_positions":len(fresh[0]),"fresh_pairs":len(freshp[0]),
            "base":metrics(fresh,freshp,np.zeros(2*D),145),
            **{n:metrics(fresh,freshp,w,cap) for n,(w,cap) in models.items()}}
    q.out.mkdir(parents=True,exist_ok=True)
    (q.out/"training.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)
if __name__=="__main__":main()
