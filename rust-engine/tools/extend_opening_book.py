"""Add independent offline continuations for plausible opponent replies."""
import argparse,json,random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import chess,chess.engine
from build_opening_book import key,sharp

def explore(job):
    sf,static,color,aggr,ids=job
    local={}
    with chess.engine.SimpleEngine.popen_uci(sf) as fish:
        fish.configure({"Threads":1,"Hash":24})
        for i in ids:
            rng=random.Random(817693+i*87+int(color)*112+int(aggr)*166)
            b=chess.Board()
            for p in range(24):
                if b.is_game_over(claim_draw=True): break
                if b.turn==color:
                    k=key(b);chosen=static.get(k) or local.get(k)
                    if not chosen:
                        out=fish.analyse(b,chess.engine.Limit(nodes=10500),multipv=min(2,b.legal_moves.count()))
                        first=out[0];best=first["score"].pov(b.turn).score(mate_score=30000)
                        near=[r["pv"][0] for r in out if best-r["score"].pov(b.turn).score(mate_score=30000)<=28]
                        aggressive=max(near,key=lambda m:(sharp(b,m),-near.index(m)))
                        chosen={"fen":b.fen(),"move":first["pv"][0].uci(),"sharp_move":aggressive.uci()}
                        local[k]=chosen
                    m=chess.Move.from_uci(chosen["sharp_move" if aggr else "move"])
                else:
                    legal=sorted(b.legal_moves,key=lambda m:m.uci())
                    # Systematically cover every first opponent reply. Vary
                    # later replies independently of the match test.
                    if p<2:
                        m=legal[i%len(legal)]
                    else:
                        out=fish.analyse(b,chess.engine.Limit(nodes=8000),multipv=min(4,len(legal)))
                        best=out[0]["score"].pov(b.turn).score(mate_score=30000)
                        likely=[r["pv"][0] for r in out if best-r["score"].pov(b.turn).score(mate_score=30000)<=78]
                        if p<=4 and i%7==0:
                            m=rng.choice(legal)
                        else:
                            m=rng.choices(likely,weights=[6,4,2,1][:len(likely)])[0]
                assert m in b.legal_moves
                b.push(m)
    return list(local.values())

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("book",type=Path);a.add_argument("stockfish");a.add_argument("out",type=Path)
    a.add_argument("--lines-per-style-side",type=int,default=84);a.add_argument("--jobs",type=int,default=8)
    q=a.parse_args()
    book=json.loads(q.book.read_text())
    table={key(chess.Board(r["fen"])):r for r in book["entries"]}
    begin=len(table)
    jobs=[]
    for c in (True,False):
        for aggr in (True,False):
            for i in range(2):
                jobs.append((q.stockfish,table,c,aggr,list(range(i,q.lines_per_style_side,2))))
    with ProcessPoolExecutor(q.jobs) as pool:
        for rows in pool.map(explore,jobs):
            for r in rows: table.setdefault(key(chess.Board(r["fen"])),r)
    book["offline_expansion"]={"base_positions":begin,"added_positions":len(table)-begin,
        "simulated_openings":q.lines_per_style_side*4,"independent_from_test":True}
    book["entries"]=sorted(table.values(),key=lambda r:r["fen"])
    q.out.write_text(json.dumps(book,separators=(",",":"))+"\n")
    print(book["offline_expansion"],"total",len(table),flush=True)
if __name__=="__main__":main()
