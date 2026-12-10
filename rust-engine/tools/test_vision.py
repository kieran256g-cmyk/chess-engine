"""Compare post-book tactical profiles on fixed positions and equal-clock games."""
import argparse,gzip,json,random,statistics
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess,chess.engine,chess.pgn

ROOT=Path(__file__).resolve().parents[1]
PROFILES=("control","vision-lite","vision-deep")

def test_position(task):
    binary,fish,configs,case,depth=task
    b=chess.Board(case["fen"])
    picks={}
    for name,cfg in configs.items():
        with chess.engine.SimpleEngine.popen_uci([binary,"--config",cfg]) as e:
            r=e.play(b,chess.engine.Limit(depth=depth),info=chess.engine.INFO_ALL)
            picks[name]={"move":r.move,"san":b.san(r.move),"nodes":r.info.get("nodes",0)}
    with chess.engine.SimpleEngine.popen_uci(fish) as sf:
        sf.configure({"Threads":1,"Hash":24})
        high=sf.analyse(b,chess.engine.Limit(nodes=330000))["pv"][0]
        moves=list(dict.fromkeys([high,*[r["move"] for r in picks.values()]]))
        info=sf.analyse(b,chess.engine.Limit(nodes=680000),root_moves=moves,multipv=len(moves))
        grades={x["pv"][0]: max(-900,min(900,x["score"].pov(b.turn).score(mate_score=1600))) for x in info}
        best=max(grades.values())
        for v in picks.values():
            move=v.pop("move")
            v["cp"]=grades[move];v["gap"]=best-grades[move]
    return {**case,"best_score":best,"profiles":picks}

def arena(task):
    binary,config,trial,label,color,sequence,ms,cap,idx=task
    b=chess.Board()
    for u in sequence:b.push_uci(u)
    token=object()
    with chess.engine.SimpleEngine.popen_uci([binary,"--config",config]) as a,          chess.engine.SimpleEngine.popen_uci([binary,"--config",trial]) as z:
        for _ in range(cap):
            if b.outcome(claim_draw=True): break
            e=z if b.turn==color else a
            m=e.play(b,chess.engine.Limit(time=ms/1000),game=token).move
            assert m in b.legal_moves
            b.push(m)
    o=b.outcome(claim_draw=True)
    result="unfinished" if o is None else ("draw" if o.winner is None else "win" if o.winner==color else "loss")
    pg=chess.pgn.Game.from_board(b)
    pg.headers.update(Event=f"Post-book tactical vision pair {idx+1}; {ms} ms/move",
        White=label if color else "control",Black="control" if color else label,Result=o.result() if o else "*")
    return {"pair":idx+1,"result":result,"color":"white" if color else "black","pgn":str(pg)}

def historical():
    data=ROOT/"opening-expanded-results"
    matches=json.loads((data/"ladder.json").read_text())["games"]
    history=[]
    for l in range(9):
        with (data/f"level-{l}.pgn").open() as f:
            rows=[r for r in matches if r["level"]==l]
            for row in rows:
                g=chess.pgn.read_game(f)
                targets={(6,"white"):9,(6,"black"):20,(4,"white"):23,(4,"black"):10,
                         (5,"black"):10,(7,"black"):11}
                at=targets.get((l,row["bot_color"]))
                if row["profile"]!="Aggressive book" or row["result"]!="loss" or at is None:continue
                b=g.board();c=row["bot_color"]=="white"
                for m in g.mainline_moves():
                    if b.fullmove_number==at and b.turn==c:
                        history.append({"group":"historical","case":f"level {l}, {row['bot_color']}, move {at}",
                                        "fen":b.fen(),"played":b.san(m)})
                        break
                    b.push(m)
    return history

def key(fen):return " ".join(fen.split()[:4])
def fresh_tactics():
    path=ROOT/"teacher-results/tactics-fresh-pairs.json.gz"
    with gzip.open(path,"rt") as f:rows=json.load(f)
    rng=random.Random(168513);rng.shuffle(rows)
    result=[];keys=set()
    for r in rows:
        k=key(r["root"])
        if k in keys:continue
        if abs(r["good_cp"]-r["bad_cp"])<135:continue
        b=chess.Board(r["root"])
        if b.fullmove_number<6:continue
        if abs(r["good_cp"])>350:continue
        keys.add(k)
        result.append({"group":"fresh","case":f"fresh {len(result)+1}","fen":r["root"]})
        if len(result)>=24:break
    return result

def starts(seed):
    path=ROOT/"teacher-results/confirmation-games.json.gz"
    with gzip.open(path,"rt") as f: games=json.load(f)["games"]
    rng=random.Random(seed);rng.shuffle(games)
    out=[];used=set()
    for g in games:
        n=rng.choice((9,10,11,12,13,14,15))
        if len(g["moves"])<n+8:continue
        b=chess.Board()
        for m in g["moves"][:n]:b.push_uci(m)
        k=key(b.fen())
        if k in used:continue
        used.add(k);out.append(g["moves"][:n])
        if len(out)>=12:break
    assert len(out)>=12
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary",type=Path);p.add_argument("stockfish")
    p.add_argument("out",type=Path);p.add_argument("--jobs",type=int,default=8)
    p.add_argument("--variants",nargs="+",default=list(PROFILES[1:]))
    p.add_argument("--arena-seed",type=int,default=11305)
    p.add_argument("--control",type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    configs={}
    profiles=("control",*a.variants)
    for name in profiles:
        src=(a.control if name=="control" and a.control else ROOT/("postbook-control.json" if name=="control" else f"{name}.json"))
        original=json.loads(src.read_text())
        original.pop("opening_book",None)
        for k in ["position_model","move_model","tactical_model","threat_eval","activity_eval"]:
            if original.get(k):
                original[k]=str((ROOT/original[k]).resolve())
        debug=a.out/f"internal-{name}.json"
        debug.write_text(json.dumps(original))
        configs[name]=str(debug.resolve())
    binary=str(a.binary.resolve())
    cases=historical()+fresh_tactics()
    with ProcessPoolExecutor(a.jobs) as pool:
        job=[(binary,a.stockfish,configs,c,4) for c in cases]
        rows=list(pool.map(test_position,job))
    summary={}
    for g in ("historical","fresh"):
        ss=[r for r in rows if r["group"]==g]
        summary[g]={k:{"count":len(ss),"mean_gap":round(statistics.mean(r["profiles"][k]["gap"] for r in ss),2),
                         "two_point_errors":sum(r["profiles"][k]["gap"]>=200 for r in ss),
                         "median_nodes":int(statistics.median(r["profiles"][k]["nodes"] for r in ss))}
                    for k in profiles}
    (a.out/"position-results.json").write_text(json.dumps({"summary":summary,"positions":rows},indent=2)+"\n")
    print("Position tests",summary,flush=True)
    for r in rows:
        if r["group"]=="historical":print(r["case"],r["played"],r["profiles"],flush=True)
    roster=starts(a.arena_seed)
    for label in a.variants:
        task=[(binary,configs["control"],configs[label],label,c,m,55,175,i)
              for i,m in enumerate(roster) for c in (chess.WHITE,chess.BLACK)]
        with ProcessPoolExecutor(a.jobs) as pool:
            games=list(pool.map(arena,task))
        (a.out/f"{label}.pgn").write_text("\n\n".join(r.pop("pgn") for r in games)+"\n")
        tally=dict(Counter(r["result"] for r in games))
        (a.out/f"{label}.json").write_text(json.dumps({"summary":tally,"starts":roster,"games":games},indent=2)+"\n")
        print(label,"equal time",tally,flush=True)
if __name__=="__main__":main()
