"""Build game-separated offline training and fresh test sets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import random

import chess
import chess.engine

def load(p):
    with gzip.open(p,"rt") as f: return json.load(f)

def key(fen):
    return " ".join(fen.split()[:4])

def sample(games, seed, limit, per_game, excluded):
    rng=random.Random(seed)
    local=set()
    selected=[]
    for g in games:
        choices=list(g["samples"])
        rng.shuffle(choices)
        n=0
        for fen,_,_ in choices:
            k=key(fen)
            if k in excluded or k in local: continue
            local.add(k);selected.append((fen,g["id"]));n+=1
            if n==per_game: break
    rng.shuffle(selected)
    selected=selected[:limit]
    excluded.update(key(f) for f,_ in selected)
    return selected

def label(job):
    sf,nodes,positions=job
    rows=[]
    with chess.engine.SimpleEngine.popen_uci(sf) as engine:
        engine.configure({"Threads":1,"Hash":32})
        for fen,game in positions:
            board=chess.Board(fen)
            info=engine.analyse(board,chess.engine.Limit(nodes=nodes))
            score=info["score"].white().score(mate_score=1400)
            rows.append({"fen":fen,"game":game,"cp":max(-850,min(850,score))})
    return rows

def grade(sf,nodes,positions,jobs):
    with ProcessPoolExecutor(jobs) as pool:
        return [r for batch in pool.map(label,[(sf,nodes,positions[i::jobs]) for i in range(jobs)]) for r in batch]

def save(path,data):
    with gzip.open(path,"wt") as f: json.dump(data,f)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stockfish")
    p.add_argument("training",type=Path)
    p.add_argument("fresh",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--jobs",type=int,default=7)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    trainpath=a.out/"training-labelled.json.gz"
    validationpath=a.out/"validation-labelled.json.gz"
    testpath=a.out/"fresh-test-labelled.json.gz"
    if not trainpath.exists() or not validationpath.exists():
        source=load(a.training)
        gs=list(source["games"])
        random.Random(99049).shuffle(gs)
        used=set()
        tr=sample(gs[:174],7123,4850,29,used)
        va=sample(gs[174:],5533,870,22,used)
        print("Selected training and development positions:",len(tr),len(va),flush=True)
        save(trainpath,{"seed":source["seed"],"nodes":28000,"rows":grade(a.stockfish,28000,tr,a.jobs)})
        save(validationpath,{"seed":source["seed"],"nodes":55000,"rows":grade(a.stockfish,55000,va,a.jobs)})
    tr,va=load(trainpath),load(validationpath)
    used={key(r["fen"]) for r in tr["rows"]+va["rows"]}
    fresh=load(a.fresh)
    assert fresh["seed"]!=tr["seed"]
    if not testpath.exists():
        ts=sample(fresh["games"],11263,850,12,set(used))
        print("Selected fresh test positions:",len(ts),flush=True)
        save(testpath,{"seed":fresh["seed"],"nodes":100000,"rows":grade(a.stockfish,100000,ts,a.jobs)})
    ts=load(testpath)
    a1={key(r["fen"]) for r in tr["rows"]};a2={key(r["fen"]) for r in va["rows"]};a3={key(r["fen"]) for r in ts["rows"]}
    assert not(a1&a2 or a1&a3 or a2&a3)
    assert not {r["game"] for r in tr["rows"]}&{r["game"] for r in va["rows"]}
    audit={"training":len(a1),"development":len(a2),"fresh":len(a3),"position_overlap":0,
           "fresh_game_seed":ts["seed"],"training_game_seed":tr["seed"],
           "fresh_keys_sha256":hashlib.sha256("\n".join(sorted(a3)).encode()).hexdigest()}
    (a.out/"split-audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(audit,flush=True)
if __name__=="__main__": main()
