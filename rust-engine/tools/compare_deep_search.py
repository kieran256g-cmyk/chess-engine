"""Compare time to depth and move quality on the same middlegame positions."""
import argparse
import json
import math
import random
import statistics
import time
from contextlib import ExitStack
from pathlib import Path
from shlex import split

import chess
import chess.engine
from teacher_data import load

ROOT=Path(__file__).resolve().parents[1]


def percent(values, p):
    o=sorted(values)
    at=(len(o)-1)*p
    i=math.floor(at)
    return o[i]+(o[math.ceil(at)]-o[i])*(at-i)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", action="append", required=True, metavar="LABEL=COMMAND")
    p.add_argument("--stockfish", required=True)
    p.add_argument("--depth", type=int, default=7)
    p.add_argument("--ms", type=int, default=110)
    p.add_argument("--positions", type=int, default=24)
    p.add_argument("--holdout", type=Path, default=ROOT/"accuracy-results/fresh-sound-final.json.gz")
    p.add_argument("--only-exact", action="store_true", help="Fail if fixed-depth score, move or node count differs")
    p.add_argument("--out", type=Path, required=True)
    a=p.parse_args()
    source=load(a.holdout)
    rows=list(source["rows"])
    random.Random(835127).shuffle(rows)
    fens=[]; games=set()
    for r in rows:
        board=chess.Board(r["fen"])
        if r["game"] in games or abs(r["cp"])>300 or board.is_game_over(claim_draw=True) or board.legal_moves.count()<8:
            continue
        games.add(r["game"]);fens.append(r["fen"])
        if len(fens)>=a.positions:break
    names=[]; cmds=[]
    for e in a.engine:
        name, line=e.split("=",1)
        names.append(name);cmds.append(split(line))
    data={f:{n:{} for n in names} for f in fens}
    active_choices={}
    with ExitStack() as stack:
        runners=[stack.enter_context(chess.engine.SimpleEngine.popen_uci(c)) for c in cmds]
        for i, f in enumerate(fens):
            b=chess.Board(f)
            active_choices[f]=set()
            for kind,lim in (("fixed",chess.engine.Limit(depth=a.depth)),("timed",chess.engine.Limit(time=a.ms/1000))):
                for j in range(len(names)):
                    k=(j+i)%len(names)
                    engine=runners[k]
                    t=time.perf_counter()
                    r=engine.play(b,lim,game=object(),info=chess.engine.INFO_ALL)
                    elapsed=1000*(time.perf_counter()-t)
                    assert r.move in b.legal_moves
                    row={"wall_ms":round(elapsed,3),"nodes":r.info.get("nodes"),
                         "depth":r.info.get("depth"),
                         "move":r.move.uci(),
                         "score":str(r.info.get("score"))}
                    data[f][names[k]][kind]=row
                    if kind=="timed":active_choices[f].add(r.move)
                if kind=="fixed" and a.only_exact:
                    assert len({(data[f][n][kind]["move"],data[f][n][kind]["score"],data[f][n][kind]["nodes"]) for n in names})==1, data[f]
    # Score after the timed portion, never competing for CPU with it.
    with chess.engine.SimpleEngine.popen_uci(a.stockfish) as teacher:
        teacher.configure({"Threads":1,"Hash":32})
        for f in fens:
            b=chess.Board(f)
            good=teacher.analyse(b,chess.engine.Limit(nodes=43000),game=object())["pv"][0]
            grades={}
            for m in sorted(active_choices[f]|{good},key=lambda m:m.uci()):
                grade=teacher.analyse(b,chess.engine.Limit(nodes=25000),root_moves=[m],game=object())
                grades[m.uci()]=grade["score"].pov(b.turn).score(mate_score=1500)
            m=max(grades.values())
            for n in names:
                r=data[f][n]["timed"]
                r["teacher_loss_cp"]=m-grades[r["move"]]
    summary={}
    for n in names:
        fixed=[data[f][n]["fixed"] for f in fens]
        timed=[data[f][n]["timed"] for f in fens]
        summary[n]={"median_ms_at_depth":round(statistics.median(r["wall_ms"] for r in fixed),2),
                    "p90_ms_at_depth":round(percent([r["wall_ms"] for r in fixed],.90),2),
                    "median_nodes_at_depth":statistics.median(r["nodes"] for r in fixed),
                    "median_depth_at_ms":statistics.median(r["depth"] for r in timed),
                    "mean_teacher_loss_at_ms_cp":round(statistics.mean(r["teacher_loss_cp"] for r in timed),2),
                    "moves_losing_150cp_at_ms":sum(r["teacher_loss_cp"]>=150 for r in timed)}
    info={"positions":len(fens),"depth":a.depth,"ms":a.ms,"summary":summary,"results":data}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(info,indent=2)+"\n")
    print(json.dumps(info|{"results":None},indent=2),flush=True)


if __name__=="__main__":
    main()
