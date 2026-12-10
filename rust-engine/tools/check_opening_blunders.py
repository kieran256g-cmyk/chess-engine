from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,gzip,random,sys
import chess,chess.engine,chess.pgn

R=Path(__file__).resolve().parents[1]
D=R/"teacher-results"
ENGINE=R/"target/release/kieran-chess"
SF=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else None
KEY=lambda fen:" ".join(fen.split()[:4])
FIRST=("e4","d4","c4","Nf3","e4","d4","g3","e4","b3","e4")
REPLY={
    "e4":("e5","c5","c6","e6","d5","Nf6","d6","g6","c5","e5"),
    "d4":("d5","Nf6","f5","g6","d5","Nf6","e6","c5","d5","Nf6"),
    "c4":("e5","Nf6","c5","e6","g6","c6","e5","Nf6","c5","e6"),
}
def score(info,color):return info["score"].pov(color).score(mate_score=1500)

def grade(fish,b,chosen,color):
    best=fish.analyse(b,chess.engine.Limit(nodes=50000))
    principal=best["pv"][0]
    if principal==chosen:
        cp=score(best,color);return cp,cp,principal,False,b.variation_san(best["pv"][:5])
    both=fish.analyse(b,chess.engine.Limit(nodes=85000),root_moves=[principal,chosen],multipv=2)
    scores={r["pv"][0]:r for r in both}
    best_cp=max(score(r,color) for r in both)
    played_cp=score(scores[chosen],color)
    line=b.variation_san(scores[chosen]["pv"][:5])
    confirmed=False
    if best_cp-played_cp>=120:
        deeper=fish.analyse(b,chess.engine.Limit(nodes=350000))
        principal=deeper["pv"][0]
        if principal==chosen:
            cp=score(deeper,color);return cp,cp,principal,False,b.variation_san(deeper["pv"][:5])
        rr=fish.analyse(b,chess.engine.Limit(nodes=650000),root_moves=[principal,chosen],multipv=2)
        scores={r["pv"][0]:r for r in rr}
        top=max(rr,key=lambda r:score(r,color))
        best_cp=score(top,color);played_cp=score(scores[chosen],color)
        principal=top["pv"][0];line=b.variation_san(scores[chosen]["pv"][:5])
        confirmed=True
    return best_cp,played_cp,principal,confirmed,line

def opponent(fish,b,i,rng):
    if not b.move_stack:
        return b.parse_san(FIRST[i])
    if len(b.move_stack)==1:
        first=b.root().san(b.move_stack[0])
        if first in REPLY:
            return b.parse_san(REPLY[first][i])
    lines=fish.analyse(b,chess.engine.Limit(nodes=24000),multipv=min(4,b.legal_moves.count()))
    best=score(lines[0],b.turn)
    plausible=[r["pv"][0] for r in lines if best-score(r,b.turn)<=70]
    return rng.choices(plausible,weights=[6,4,2,1][:len(plausible)])[0]

def game(job):
    version,color,i=job
    cmd=[str(ENGINE)]
    cmd+=["--config",str(R/("opening-expanded.json" if version=="standard" else "aggressive-opening-expanded.json"))]
    b=chess.Board();g=chess.pgn.Game();n=g;rng=random.Random(11107+750*i+int(color))
    token=object();rows=[]
    with chess.engine.SimpleEngine.popen_uci(cmd) as bot, chess.engine.SimpleEngine.popen_uci(str(SF)) as fish:
        fish.configure({"Threads":1,"Hash":24})
        for _ in range(24):
            if b.outcome(claim_draw=True):break
            if b.turn==color:
                r=bot.play(b,chess.engine.Limit(time=.055),game=token,info=chess.engine.INFO_ALL)
                m=r.move
                assert m in b.legal_moves
                best,val,alt,confirmed,pv=grade(fish,b,m,color)
                row=dict(ply=len(b.move_stack)+1,notation=("%s."%b.fullmove_number if b.turn else "%s..."%b.fullmove_number)+b.san(m),
                         fen=b.fen(),key=KEY(b.fen()),played_cp=val,best_cp=best,alternative=b.san(alt),
                         gap=best-val,confirmed=confirmed,played_line=pv,before_moves=[z.uci() for z in b.move_stack],
                         book=r.info.get("string","").startswith("opening-book"),
                         blunder=confirmed and best>=-200 and best-val>=200)
                rows.append(row);n=n.add_variation(m)
                n.set_eval(chess.engine.PovScore(chess.engine.Cp(val),color))
                if row["blunder"]:
                    n.comment+=f" Opening blunder; Stockfish preferred {row['alternative']}. Played line: {pv}."
            else:
                m=opponent(fish,b,i,rng)
                n=n.add_variation(m)
            b.push(m)
    name="Standard book" if version=="standard" else "Aggressive book"
    g.headers["Event"]=f"Opening check from move one; run {i+1}"
    g.headers["White"]=name if color else "Stockfish 19 (varied)"
    g.headers["Black"]="Stockfish 19 (varied)" if color else name
    outcome=b.outcome(claim_draw=True)
    g.headers["Result"]=outcome.result() if outcome else "*"
    return dict(version=version,color="white" if color else "black",seed=i,rows=rows,pgn=str(g))

def main():
    if SF is None: raise SystemExit("Usage: python tools/check_opening_blunders.py /path/to/stockfish")
    (R/"opening-expanded-results").mkdir(exist_ok=True)
    jobs=[(v,c,i) for v in ("standard","aggressive") for c in (True,False) for i in range(10)]
    with ProcessPoolExecutor(5) as p:
        games=list(p.map(game,jobs))
    used=set()
    for n in ("training","validation"):
        with gzip.open(D/f"{n}-labelled.json.gz","rt") as f:
            used.update(KEY(r["fen"]) for r in json.load(f)["rows"])
    with gzip.open(D/"quiet-training-leaves.json.gz","rt") as f:
        used.update(KEY(r["fen"]) for r in json.load(f))
    summaries={}
    for v in ('standard','aggressive'):
        selected=[g for g in games if g["version"]==v]
        rows=[r for g in selected for r in g["rows"]]
        misses=[r for r in rows if r["blunder"]]
        for r in rows:r["training_overlap"]=r["key"] in used
        distinct={(r["key"],r["notation"]) for r in misses}
        summary=dict(games=len(selected),moves=len(rows),unique_positions=len({r["key"] for r in rows}),
                     book_moves=sum(r["book"] for r in rows),book_blunders=sum(r["book"] for r in misses),
                     missed_moves=len(misses),distinct_blunders=len(distinct),
                     blunder_games=sum(any(r["blunder"] for r in g["rows"]) for g in selected),
                     white_blunders=sum(sum(r["blunder"] for r in g["rows"]) for g in selected if g["color"]=="white"),
                     black_blunders=sum(sum(r["blunder"] for r in g["rows"]) for g in selected if g["color"]=="black"),
                     fresh_distinct_blunders=len({(r["key"],r["notation"]) for r in misses if not r["training_overlap"]}))
        summaries[v]=summary
        print(v,summary,flush=True)
        for r in sorted(rows,key=lambda r:r["gap"],reverse=True)[:5]:
            print({k:r[k] for k in ('notation','best_cp','played_cp','alternative','gap','played_line','blunder','training_overlap')})
    (R/"opening-expanded-results"/"opening-retest.pgn").write_text("\n\n".join(g.pop("pgn") for g in games)+"\n")
    (R/"opening-expanded-results"/"opening-retest.json").write_text(json.dumps({"summary":summaries,"games":games},indent=2)+"\n")
if __name__=="__main__":main()
