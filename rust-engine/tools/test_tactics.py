"""Compare the optional tactics preset with the original at equal time."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import chess
import chess.engine
import chess.pgn

from selfplay_loop import ARENA


def game(job):
    binary, config, opening, idx, tactical_side, ms = job
    b=chess.Board()
    for san in opening.split():
        b.push_san(san)
    token=object()
    with chess.engine.SimpleEngine.popen_uci(binary) as old,          chess.engine.SimpleEngine.popen_uci([binary,"--config",config]) as tactical:
        for _ in range(200):
            if b.outcome(claim_draw=True):
                break
            engine=tactical if b.turn==tactical_side else old
            move=engine.play(b,chess.engine.Limit(time=ms/1000),game=token).move
            assert move in b.legal_moves
            b.push(move)
    o=b.outcome(claim_draw=True)
    result="unfinished" if o is None else ("draw" if o.winner is None else
                                          "win" if o.winner==tactical_side else "loss")
    pg=chess.pgn.Game.from_board(b)
    pg.headers["Result"]=o.result() if o else "*"
    pg.headers["White"]="Tactics preset" if tactical_side else "Original"
    pg.headers["Black"]="Original" if tactical_side else "Tactics preset"
    pg.headers["Event"]=f"Tactical preset A/B; {ms} ms per move; pair {idx+1}"
    return dict(pair=idx+1,side="white" if tactical_side else "black",result=result,pgn=str(pg))


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("binary",type=Path)
    a.add_argument("config",type=Path)
    a.add_argument("out",type=Path)
    a.add_argument("--jobs",type=int,default=7)
    a.add_argument("--ms",type=int,default=45)
    a.add_argument("--pairs",type=int,default=12)
    p=a.parse_args()
    order=[0,27,8,6,19,21,31,5,17,3,25,26,28,14,4,13]
    jobs=[(str(p.binary.resolve()),str(p.config.resolve()),ARENA[i],i,c,p.ms)
          for i in order[:p.pairs] for c in (chess.WHITE,chess.BLACK)]
    with ProcessPoolExecutor(p.jobs) as pool:
        rows=list(pool.map(game,jobs))
    p.out.mkdir(parents=True,exist_ok=True)
    (p.out/"tactics-arena.pgn").write_text("\n\n".join(row.pop("pgn") for row in rows)+"\n")
    summary={"same_position_evaluator":True,"move_budget_ms":p.ms,
             "wins":0,"draws":0,"losses":0,"unfinished":0}
    for row in rows:
        summary[{"win":"wins","draw":"draws","loss":"losses","unfinished":"unfinished"}[row["result"]]]+=1
    (p.out/"tactics-arena.json").write_text(json.dumps({"summary":summary,"games":rows},indent=2)+"\n")
    print(summary,flush=True)


if __name__=="__main__":
    main()
