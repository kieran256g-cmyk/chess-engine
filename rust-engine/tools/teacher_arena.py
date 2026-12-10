"""Head-to-head timed tests on fresh starts not used for training or scoring."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import random

import chess
import chess.engine
import chess.pgn
from teacher_data import key,load

def game(job):
    binary,path,names,sequence,i,challenger,ms,cap=job
    b=chess.Board()
    for m in sequence:b.push_uci(m)
    s=b.fen()
    ch,inc=names
    token=object()
    def command(name):
        return [binary] if name=="original" else [binary,"--config",str(path/f"arena-{name}.json")]
    with chess.engine.SimpleEngine.popen_uci(command(inc)) as old,          chess.engine.SimpleEngine.popen_uci(command(ch)) as new:
        for _ in range(cap):
            if b.outcome(claim_draw=True):break
            eng=new if b.turn==challenger else old
            m=eng.play(b,chess.engine.Limit(time=ms/1000),game=token).move
            assert m in b.legal_moves
            b.push(m)
    o=b.outcome(claim_draw=True)
    r="unfinished" if o is None else ("draw" if o.winner is None else "win" if o.winner==challenger else "loss")
    pgn=chess.pgn.Game.from_board(b)
    pgn.headers["Result"]=o.result() if o else "*"
    pgn.headers["White"]=ch if challenger else inc
    pgn.headers["Black"]=inc if challenger else ch
    pgn.headers["Event"]=f"Teacher evaluator pair {i}; {ms} ms per move"
    return {"pair":i,"start_fen":s,"challenger":"white" if challenger else "black","result":r,"pgn":str(pgn)}

def starts(data,pairs,seed,skip,source_name="fresh-games.json.gz"):
    disallow=set()
    for name in ("training","validation","fresh-test"):
        disallow.update(key(row["fen"]) for row in load(data/f"{name}-labelled.json.gz")["rows"])
    source=load(data/source_name)
    games=list(source["games"]);rng=random.Random(seed);rng.shuffle(games)
    picked=[]
    for g in games:
        if g["id"] in skip:continue
        n=rng.choice((8,9,10,11,12,13,14))
        if len(g["moves"])<n+12:continue
        b=chess.Board()
        line=g["moves"][:n]
        for m in line:b.push_uci(m)
        k=key(b.fen())
        if k in disallow:continue
        disallow.add(k)
        picked.append({"id":g["id"],"line":line,"fen":b.fen()})
        if len(picked)>=pairs:break
    if len(picked)<pairs: raise ValueError("not enough disjoint fresh starts")
    return picked

def run(binary,data,names,tag,roster,jobs,ms,cap):
    pairs=[(binary,data,names,s["line"],i,color,ms,cap) for i,s in enumerate(roster,1) for color in (True,False)]
    with ProcessPoolExecutor(jobs) as pool:
        rows=list(pool.map(game,pairs))
    counts=Counter(r["result"] for r in rows)
    done=len(rows)-counts["unfinished"]
    summary={"challenger":names[0],"incumbent":names[1],"wins":counts["win"],
             "draws":counts["draw"],"losses":counts["loss"],"unfinished":counts["unfinished"],
             "completed":done,"points_pct":round(100*(counts["win"]+.5*counts["draw"])/done,1) if done else None,
             "ms_per_move":ms,"ply_cap":cap}
    pgns=[r.pop("pgn") for r in rows]
    (data/f"{tag}.pgn").write_text("\n\n".join(pgns)+"\n")
    (data/f"{tag}.json").write_text(json.dumps({"summary":summary,"starts":roster,"games":rows},indent=2)+"\n")
    print(tag,summary,flush=True)
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary",type=Path);p.add_argument("data",type=Path)
    p.add_argument("--jobs",type=int,default=8);p.add_argument("--pairs",type=int,default=14)
    p.add_argument("--ms",type=int,default=55);p.add_argument("--cap",type=int,default=170)
    a=p.parse_args()
    d=a.data.resolve()
    for keyname in ("teacher-structure","teacher-attack"):
        (d/f"arena-{keyname}.json").write_text(json.dumps({"position_model":f"{keyname}.json"},indent=2)+"\n")
    roster=starts(d,a.pairs,7712,set())
    result=[]
    for k in ("teacher-structure","teacher-attack"):
        result.append(run(str(a.binary.resolve()),d,(k,"original"),f"{k}-match",roster,a.jobs,a.ms,a.cap))
    passed=[r for r in result if r["completed"]>=16 and r["wins"]>r["losses"]]
    progressed="original"
    if passed:
        lead=max(passed,key=lambda r:r["points_pct"])["challenger"]
        other=next((r["challenger"] for r in passed if r["challenger"]!=lead),"original")
        reserve=starts(d,12,49811,{r["id"] for r in roster})
        confirm=run(str(a.binary.resolve()),d,(lead,other),"fresh-confirmation",reserve,a.jobs,a.ms,a.cap)
        result.append(confirm)
        if other=="original":
            prior=next(r for r in passed if r["challenger"]==lead)
            if prior["wins"]+confirm["wins"]>prior["losses"]+confirm["losses"]:
                progressed=lead
        else:
            progressed=other if confirm["losses"]>confirm["wins"] else lead
    out={"matches":result,"selected":progressed,"original_default_changed":False}
    (d/"arena-summary.json").write_text(json.dumps(out,indent=2)+"\n")
    print("Selected",progressed,flush=True)
if __name__=="__main__":main()
