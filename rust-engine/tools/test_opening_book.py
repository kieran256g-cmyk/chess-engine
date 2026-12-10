"""From-move-one Stockfish ladder; compare one evaluator with both book styles."""
import argparse,json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import chess,chess.engine,chess.pgn

def game(job):
    engine,stockfish,config,variant,level,color,ms,cap,rep=job
    b=chess.Board();token=object();hit=[];book_left=False
    cmd=[engine,"--config",config]
    with chess.engine.SimpleEngine.popen_uci(cmd) as bot, chess.engine.SimpleEngine.popen_uci(stockfish) as sf:
        sf.configure({"Threads":1,"Hash":16,"Skill Level":level,"UCI_LimitStrength":False})
        for _ in range(cap):
            if b.outcome(claim_draw=True):break
            if b.turn==color:
                pick=bot.play(b,chess.engine.Limit(time=ms/1000),game=token,info=chess.engine.INFO_ALL)
                move=pick.move
                in_book=pick.info.get("string","").startswith("opening-book")
                if in_book:
                    assert not book_left and "nodes" not in pick.info
                    hit.append(len(b.move_stack)+1)
                else:book_left=True
            else:
                move=sf.play(b,chess.engine.Limit(depth=max(6,level+2)),game=token).move
            assert move in b.legal_moves
            b.push(move)
    o=b.outcome(claim_draw=True)
    result="unfinished" if o is None else ("draw" if o.winner is None else ("win" if o.winner==color else "loss"))
    pgn=chess.pgn.Game.from_board(b)
    pgn.headers.update(Event=f"Book comparison from move one; skill {level}; repetition {rep+1}",
                       White=variant if color else f"Stockfish skill {level}",
                       Black=variant if not color else f"Stockfish skill {level}",
                       Result=o.result() if o else "*")
    nodes=list(pgn.mainline())
    for i in hit:nodes[i-1].comment="Opening book; no search."
    return {"profile":variant,"level":level,"bot_color":"white" if color else "black",
            "result":result,"book_plies":hit,"pgn":str(pgn)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary",type=Path);p.add_argument("stockfish")
    p.add_argument("output",type=Path);p.add_argument("--jobs",type=int,default=6)
    p.add_argument("--ms",type=int,default=55);p.add_argument("--cap",type=int,default=180)
    p.add_argument("--start",type=int,default=0);p.add_argument("--max-level",type=int,default=8)
    p.add_argument("--repeats",type=int,default=1)
    p.add_argument("--standard-config",type=Path)
    p.add_argument("--aggressive-config",type=Path)
    a=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    profiles={"No book":root/"teacher-results/best-teacher.json",
              "Standard book":a.standard_config or root/"opening.json",
              "Aggressive book":a.aggressive_config or root/"aggressive-opening.json"}
    a.output.mkdir(parents=True,exist_ok=True)
    running=[]
    for level in range(a.start,a.max_level+1):
        jobs=[(str(a.binary.resolve()),a.stockfish,str(file),label,level,c,a.ms,a.cap,r)
              for label,file in profiles.items() for r in range(a.repeats) for c in (True,False)]
        with ProcessPoolExecutor(a.jobs) as pool:
            rows=list(pool.map(game,jobs))
        level_log={label:dict(Counter(g["result"] for g in rows if g["profile"]==label)) for label in profiles}
        for g in rows:g["book_moves"]=len(g["book_plies"])
        (a.output/f"level-{level}.pgn").write_text("\n\n".join(g.pop("pgn") for g in rows)+"\n")
        running.extend(rows)
        (a.output/"ladder.json").write_text(json.dumps({"budget_ms":a.ms,"games":running},indent=2)+"\n")
        print("Level",level,level_log,{k:[g["book_moves"] for g in rows if g["profile"]==k] for k in profiles},flush=True)
if __name__=="__main__":main()
