"""Generate offline counterfactual pairs with Stockfish's opponent replies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import random
from pathlib import Path
import chess
import chess.engine
from teacher_data import key, load, save

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"accuracy-results"

def collect(job):
    sf, seed, rows = job
    rng=random.Random(seed)
    out=[]
    with chess.engine.SimpleEngine.popen_uci(sf) as e:
        e.configure({"Threads":1,"Hash":24})
        for r in rows:
            b=chess.Board(r["fen"])
            if abs(r["cp"])>380 or b.is_game_over(claim_draw=True):
                continue
            strong=e.analyse(b,chess.engine.Limit(nodes=15000),game=object())
            best=strong["pv"][0]
            opts=[m for m in b.legal_moves if m!=best and
                  (b.gives_check(m) or b.is_capture(m) or m.promotion)]
            if not opts:
                continue
            # Give the model a close alternative when one exists, not only
            # obviously hanging pieces; limit each root to one pair.
            shortlist=e.analyse(b,chess.engine.Limit(nodes=29000),
                                root_moves=[best,*opts],multipv=min(4,len(opts)+1),game=object())
            good=next((v for v in shortlist if v["pv"][0]==best),None)
            best_score=strong["score"].pov(b.turn).score(mate_score=1100)
            if good is None or len(good["pv"])<2 or abs(best_score)>700:
                continue
            other=[]
            for v in shortlist:
                if v["pv"][0]==best or len(v["pv"])<2: continue
                gap=good["score"].pov(b.turn).score(mate_score=1100)-v["score"].pov(b.turn).score(mate_score=1100)
                if 55<=gap<=600:
                    other.append((v,gap))
            if not other: continue
            inferior,gap=rng.choice(other)
            def leaf(v):
                c=b.copy()
                sans=[]
                for m in v["pv"][:2]:
                    sans.append(c.san(m));c.push(m)
                return dict(fen=c.fen(),cp=max(-800,min(800,v["score"].white().score(mate_score=1100))),
                            moves=sans)
            out.append(dict(root=r["fen"],game=r["game"],good=leaf(good),bad=leaf(inferior),gap=gap))
    return out

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("stockfish");a.add_argument("--jobs",type=int,default=4,choices=range(1,5))
    q=a.parse_args()
    block=set()
    for source in ROOT.glob("teacher-results/*labelled.json.gz"):
        block.update(key(x["fen"]) for x in load(source)["rows"])
    for source in OUT.glob("fresh*.json.gz"):
        if source.name not in {"fresh-forcing-training.json.gz","fresh-forcing-test.json.gz"}:
            block.update(key(x["fen"]) for x in load(source)["rows"])
    for mode in ("training","test"):
        body=load(OUT/f"fresh-forcing-{mode}.json.gz")
        rng=random.Random(body["seed"])
        rows=list(body["rows"]);rng.shuffle(rows)
        with ProcessPoolExecutor(q.jobs) as pool:
            pairs=[r for group in pool.map(collect,[(q.stockfish,body["seed"]+j,rows[j::q.jobs]) for j in range(q.jobs)]) for r in group]
        used=set()
        picked=[]
        for r in pairs:
            keys={key(r[x]["fen"]) for x in ("good","bad")}
            if not (keys & (block | used)):
                used.update(keys);picked.append(r)
        assert len(picked)>=15,len(picked)
        block.update(used)
        save(OUT/f"forcing-pairs-{mode}.json.gz",{"seed":body["seed"],"rows":picked,"distinct_leaves":len(used)})
        print(mode,len(picked),"Stockfish pairs",flush=True)
if __name__=="__main__":
    main()
