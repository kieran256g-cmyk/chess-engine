"""Fit tapered evaluators, selecting regularisation on development games only."""
import argparse
import gzip
import json
from pathlib import Path

import chess
import numpy as np

from selfplay_fit import features, N, EXTRA, FEATURE_NAMES

ATTACK_NAMES=["hanging_targets","hanging_material","hanging_heavy","pawn_attacks_on_pieces",
              "minor_mobility","heavy_mobility","king_ring_attacks","king_ring_undefended",
              "king_ring_attackers","minor_heavy_coordination","knight_diagonal_coordination",
              "queen_ring_attack","direct_king_attack","attacked_empty_king_ring"]
ROOT=Path(__file__).resolve().parents[1]

def attacks(board,color):
    own=board.occupied_co[color]; their=board.occupied_co[not color]
    k=board.king(not color)
    ring=chess.BB_KING_ATTACKS[k]
    mask=0;x=np.zeros(len(ATTACK_NAMES))
    minor=heavy=knight=diagonal=0
    pawn_targets=their&~board.pawns&~board.kings
    for p in chess.PIECE_TYPES:
        for s in board.pieces(p,color):
            a=int(board.attacks(s));mask|=a
            if p==chess.PAWN: x[3]+=(a&pawn_targets).bit_count()
            if p in (2,3): x[4]+=(a&~own).bit_count()
            if p in (4,5): x[5]+=(a&~own).bit_count()
            if a&ring and p!=chess.KING:
                x[8]+=1
                minor+=p in (2,3);heavy+=p in (4,5)
                knight+=p==2;diagonal+=p in (3,5)
                x[11]+=p==5
    x[6]=(mask&ring).bit_count()
    x[9]=minor*heavy;x[10]=knight*diagonal
    x[12]=bool(mask&chess.BB_SQUARES[k])
    x[13]=(mask&ring&~board.occupied).bit_count()
    return mask,ring,x

def attack_features(board):
    white,wr,wx=attacks(board,True)
    black,br,bx=attacks(board,False)
    wx[7]=(white&~black&wr).bit_count();bx[7]=(black&~white&br).bit_count()
    for x,c,a,d in [(wx,False,white,black),(bx,True,black,white)]:
        target=board.occupied_co[c]&a&~d
        for p,value in enumerate((1,3,3,5,9),1):
            count=(board.pieces_mask(p,c)&target).bit_count()
            x[0]+=count;x[1]+=count*value
            if p in (4,5): x[2]+=count
    return wx-bx

def feature_row(board):
    p,base=features(board)
    atk=attack_features(board)
    return p,np.r_[base,atk]

def dataset(path):
    with gzip.open(path,"rt") as f:
        data=json.load(f)
    xs,y,stages=[],[],[]
    for row in data["rows"]:
        p,x=feature_row(chess.Board(row["fen"]))
        f=p/24.
        xs.append(np.r_[x*f,x*(1-f)])
        y.append(row["cp"]); stages.append(p)
    return np.array(xs),np.array(y),np.array(stages)

def select(xs,dim):
    full=N+EXTRA+len(ATTACK_NAMES)
    return np.c_[xs[:,:dim],xs[:,full:full+dim]]

def metrics(y,pred,stages):
    delta=pred-y
    return {"mae":round(float(np.mean(abs(delta))),2),
            "rmse":round(float(np.sqrt(np.mean(delta*delta))),2),
            "large_errors_over_2":int(np.sum(abs(delta)>200)),
            "endgame_mae":round(float(np.mean(abs(delta[stages<=8]))),2)}

def fit(data, validation, d, prior, sharp):
    x,y,_=data;x=select(x,d)
    vx,vy,_=validation;vx=select(vx,d)
    wbest=None; loss=float("inf")
    for ridge in (18,55,130):
        for strength in ((.12,.45) if sharp else (0.,)):
            w=prior.copy()
            # Sharper examples matter, but robust weighting limits noisy outliers.
            high=1.+strength*(np.abs(y)>=200)
            for _ in range(4):
                wgt=high*np.minimum(1.,230./np.maximum(1.,abs(y-x@w)))
                wx=x*wgt[:,None]
                w=prior+np.linalg.solve(x.T@wx+ridge*np.eye(len(w)),wx.T@(y-x@prior))
            err=np.mean(abs(vy-vx@w))
            if err<loss:
                loss=err;wbest=w;settings={"ridge":ridge,"sharp_weight":strength}
    return wbest,settings

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("data",type=Path)
    args=a.parse_args()
    path=args.data
    original=json.loads((ROOT/"model/position.json").read_text())
    train=dataset(path/"training-labelled.json.gz")
    valid=dataset(path/"validation-labelled.json.gz")
    configs={}
    for name,dim,ver in [("teacher-structure",N+EXTRA,2),("teacher-attack",N+EXTRA+len(ATTACK_NAMES),3)]:
        prior=np.r_[original["middle"],np.zeros(dim-N),original["end"],np.zeros(dim-N)]
        w,settings=fit(train,valid,dim,prior,ver==3)
        v=select(valid[0],dim)
        model={"version":ver,"middle":w[:N].round(4).tolist(),"end":w[dim:dim+N].round(4).tolist(),
               "extra_middle":w[N:dim].round(6).tolist(),"extra_end":w[dim+N:].round(6).tolist(),
               "features":FEATURE_NAMES+(ATTACK_NAMES if ver==3 else []),
               "training":{"source":"Offline Stockfish 19; separate development games","positions":len(train[1]),
                           "development":metrics(valid[1],v@w,valid[2]),**settings}}
        (path/f"{name}.json").write_text(json.dumps(model,indent=2)+"\n")
        configs[name]=(dim,w)
        print(name,model["training"],flush=True)
    # This set is opened only after both model files have been frozen.
    test=dataset(path/"fresh-test-labelled.json.gz")
    stats={"original":metrics(test[1],select(test[0],N)@np.r_[original["middle"],original["end"]],test[2])}
    for name,(d,w) in configs.items():
        stats[name]=metrics(test[1],select(test[0],d)@w,test[2])
    (path/"fresh-position-results.json").write_text(json.dumps({"count":len(test[1]),"stats":stats},indent=2)+"\n")
    print(stats,flush=True)
if __name__=="__main__":main()
