"""Fit a tapered linear evaluator from the engine's own search and results."""
import argparse
import gzip
import json
from pathlib import Path
import random

import chess
import numpy as np

N, EXTRA = 385, 10
PHASE = (0, 1, 1, 2, 4, 0)
FEATURE_NAMES = ["isolated_pawns","doubled_pawns","passed_pawns","passed_progress_sq",
                 "supported_pawns","rook_semi_open","rook_open","king_shield",
                 "central_home_king","home_minors"]


def structure(board, color):
    own = board.pawns & board.occupied_co[color]
    enemy = board.pawns & board.occupied_co[not color]
    x = np.zeros(EXTRA)
    seen = 0
    for s in chess.scan_forward(own):
        f,r = s%8, s//8
        adj = (chess.BB_FILES[f-1] if f else 0) | (chess.BB_FILES[f+1] if f<7 else 0)
        x[0] += not (adj & own)
        x[1] += bool(seen & (1<<f))
        seen |= 1<<f
        forward = (chess.BB_ALL << (8*(r+1))) & chess.BB_ALL if color else (1<<(8*r))-1
        if not (enemy & forward & (adj|chess.BB_FILES[f])):
            x[2] += 1
            x[3] += max(0,(r if color else 7-r)-2)**2
        behind = r-1 if color else r+1
        if 0<=behind<8:
            x[4] += bool(own & adj & chess.BB_RANKS[behind])
    for s in board.pieces(chess.ROOK,color):
        file=chess.BB_FILES[s%8]
        if not (file&own):
            x[5]+=1
            x[6]+=not (file&enemy)
    k=board.king(color)
    f,r=k%8,k//8
    home=0 if color else 7
    ahead=r+1 if color else r-1
    if 0<=ahead<8:
        mask=(chess.BB_FILES[f-1] if f else 0)|chess.BB_FILES[f]|(chess.BB_FILES[f+1] if f<7 else 0)
        x[7]=(own & mask & chess.BB_RANKS[ahead]).bit_count()
    x[8]=r==home and f in (3,4)
    x[9]=((board.knights|board.bishops) & board.occupied_co[color] & chess.BB_RANKS[home]).bit_count()
    return x


def features(board):
    x=np.zeros(N+EXTRA)
    p = min(24,sum((len(board.pieces(piece,True))+len(board.pieces(piece,False)))*PHASE[piece-1]
                   for piece in chess.PIECE_TYPES))
    for color in (chess.WHITE,chess.BLACK):
        sign=1 if color else -1
        for piece in chess.PIECE_TYPES:
            for sq in board.pieces(piece,color):
                x[(piece-1)*64+(sq if color else sq^56)] += sign
        x[N-1] += sign * (len(board.pieces(chess.BISHOP,color))>=2)
    x[N:]=structure(board,True)-structure(board,False)
    return p,x


def model_weights(model):
    return np.array([*(model["middle"]), *model.get("extra_middle", [0]*EXTRA),
                     *(model["end"]), *model.get("extra_end", [0]*EXTRA)])


def groups(games, seed):
    random.Random(seed).shuffle(games)
    a=len(games)*70//100
    b=len(games)*85//100
    return games[:a], games[a:b], games[b:]


def build(games, exclude):
    xx, labels, outcome, remaining = [],[],[],[]
    included=set()
    for g in games:
        y=g["result"]
        for fen, score, ply in g["samples"]:
            key=" ".join(fen.split()[:4])
            if key in exclude:
                continue
            included.add(key)
            phase,x=features(chess.Board(fen))
            p=phase/24
            xx.append(np.r_[x*p,x*(1-p)])
            labels.append(score)
            outcome.append(np.nan if y is None else y)
            remaining.append(g["plies"]-ply)
    exclude.update(included)
    return np.asarray(xx),np.asarray(labels),np.asarray(outcome),np.asarray(remaining)


def metrics(calc,data):
    x,search,result,_=data
    pred=x@calc
    valid=np.isfinite(result)
    probability=1/(1+np.exp(np.clip(-pred[valid]/220,-40,40)))
    return (float(np.mean(np.abs(np.clip(pred,-750,750)-search))),
            float(np.mean((probability-(result[valid]+1)/2)**2)))


def fit(data, parent, seed):
    games=data["games"]
    split=groups(list(games),seed)
    seen=set()
    train,validation,test=[build(g,seen) for g in split]
    x,y,result,left=train
    if min(len(v[0]) for v in (train,validation,test))<100:
        raise ValueError("not enough disjoint positions to fit and test")
    prior=model_weights(parent)
    raw = x.T@x
    combined=prior
    base_mae,base_brier=metrics(prior,validation)
    best=float("inf")
    chosen=None
    # Blend deeper self-search with the final result only for completed games.
    # Unfinished games contribute search labels, not fabricated draws.
    for result_mix in (.15,.35,.50):
        mix=np.where(np.isfinite(result),result_mix*(.55+.45*np.exp(-left/45.)),0.)
        target=(1-mix)*y+mix*np.nan_to_num(result)*530
        for ridge in (24,64,144):
            w=prior+np.linalg.solve(raw+ridge*np.eye(x.shape[1]),x.T@(target-x@prior))
            mae,brier=metrics(w,validation)
            loss=.62*mae/max(base_mae,1)+.38*brier/max(base_brier,.001)
            if loss<best:
                best=loss
                chosen=[result_mix,ridge]
                combined=w
    w=combined
    before=metrics(prior,test)
    after=metrics(w,test)
    metadata={
        "method":"Self-play search and actual game outcomes; no Stockfish labels",
        "generated_games":len(games), "finished_games":sum(g["result"] is not None for g in games),
        "generated_positions":sum(len(g["samples"]) for g in games),
        "train_positions": len(train[0]),"validation_positions":len(validation[0]),"test_positions":len(test[0]),
        "parent_mae":round(before[0],3),"challenger_mae":round(after[0],3),
        "parent_brier":round(before[1],5),"challenger_brier":round(after[1],5),
        "result_mix":chosen[0],"ridge":chosen[1],"training_depth":data["depth"],"seed":data["seed"]}
    return {"version":2,"middle":w[:N].round(4).tolist(),"end":w[N+EXTRA:2*N+EXTRA].round(4).tolist(),
            "extra_middle":w[N:N+EXTRA].round(6).tolist(),
            "extra_end":w[2*N+EXTRA:].round(6).tolist(),"feature_names":FEATURE_NAMES,
            "training":metadata}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("games",type=Path)
    p.add_argument("parent",type=Path)
    p.add_argument("model",type=Path)
    a=p.parse_args()
    with gzip.open(a.games,"rt") as f:
        model=fit(json.load(f),json.loads(a.parent.read_text()),7817)
    a.model.write_text(json.dumps(model,indent=2)+"\n")
    print(json.dumps(model["training"]),flush=True)


if __name__=="__main__":
    main()
