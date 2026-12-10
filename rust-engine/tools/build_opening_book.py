"""Build standard and sharp lookup moves from the CC0 Lichess opening catalogue."""
import argparse,csv,io,json,subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import chess,chess.engine,chess.pgn

def key(b): return " ".join(b.fen().split()[:4])

def sharp(board,move):
    p=board.piece_type_at(move.from_square)
    gives=board.gives_check(move)
    points=5*gives+2*board.is_capture(move)+3*bool(move.promotion)
    if p==chess.PAWN and move.to_square%8 in (2,3,4,5):points+=2
    if p in (chess.KNIGHT,chess.BISHOP):points+=1
    board.push(move)
    moved=board.piece_at(move.to_square)
    if moved and moved.piece_type!=chess.KING and board.attackers(board.turn,move.to_square):
        points+=2
    board.pop()
    return points

def worker(job):
    sf,items=job
    result=[]
    with chess.engine.SimpleEngine.popen_uci(sf) as fish:
        fish.configure({"Threads":1,"Hash":24})
        for fen,ply,moves in items:
            b=chess.Board(fen)
            if not b.legal_moves.count():continue
            nodes=18000 if ply<=6 else 4500
            best=fish.analyse(b,chess.engine.Limit(nodes=nodes))
            preferred=best["pv"][0]
            selected=preferred
            known=[chess.Move.from_uci(m) for m,n in moves]
            alternatives=list(dict.fromkeys([preferred,*known[:4]]))
            attack=selected
            # Cross-check the variation choices offline. The default follows
            # best play unless a catalogue continuation is close.
            if len(alternatives)>1 and ply<=15:
                info=fish.analyse(b,chess.engine.Limit(nodes=nodes),
                                  root_moves=alternatives,multipv=min(len(alternatives),3))
                info=sorted(info,key=lambda r:r["score"].pov(b.turn),reverse=True)
                high=info[0]["score"].pov(b.turn)
                top=high.score(mate_score=30000)
                near=[r["pv"][0] for r in info
                      if top-r["score"].pov(b.turn).score(mate_score=30000)<=30]
                # Never choose a slower/less safe mate just for style.
                if high.is_mate():
                    selected=attack=info[0]["pv"][0]
                else:
                    selected=next((m for m in near if m in known),near[0])
                    attack=max(near,key=lambda m:(sharp(b,m),-near.index(m)))
            assert selected in b.legal_moves and attack in b.legal_moves
            result.append({"fen":fen,"move":selected.uci(),"sharp_move":attack.uci()})
    return result

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("catalogue",type=Path);a.add_argument("stockfish");a.add_argument("output",type=Path)
    a.add_argument("--max-plies",default=24,type=int);a.add_argument("--jobs",default=8,type=int)
    q=a.parse_args()
    positions={}
    n=0;eco=set()
    def add(b,nmove=None):
        k=key(b)
        if k not in positions:positions[k]=(b.fen(),b.ply(),Counter())
        if nmove: positions[k][2][nmove.uci()]+=1
    for letter in 'abcde':
        with (q.catalogue/f"{letter}.tsv").open() as f:
            for row in csv.DictReader(f,delimiter="\t"):
                n+=1;eco.add(row["eco"])
                g=chess.pgn.read_game(io.StringIO(row["pgn"]))
                if not g or g.errors:raise RuntimeError(row)
                b=g.board()
                for m in g.mainline_moves():
                    if b.ply()>=q.max_plies:break
                    add(b,m);b.push(m)
                if b.ply()<q.max_plies: add(b)
    # Any legal first move and any legal reply are covered, including unnamed
    # early deviations. Beyond that there is no claim of exhaustive coverage.
    b=chess.Board()
    for m in list(b.legal_moves):
        b.push(m);add(b)
        for reply in list(b.legal_moves):
            b.push(reply);add(b);b.pop()
        b.pop()
    items=[(f,p,c.most_common()) for f,p,c in positions.values()]
    print("Scoring",len(items),"positions from",n,"named lines",flush=True)
    with ProcessPoolExecutor(q.jobs) as pool:
        rows=[r for block in pool.map(worker,[(q.stockfish,items[i::q.jobs]) for i in range(q.jobs)]) for r in block]
    rows.sort(key=lambda x:x["fen"])
    origin=subprocess.check_output(["git","-C",str(q.catalogue),"rev-parse","HEAD"],text=True).strip()
    book={"version":1,"source":"Lichess chess-openings / CC0","source_commit":origin,"teacher":"Stockfish 19 offline",
          "max_plies":q.max_plies,"named_lines":n,"eco_codes":len(eco),"entries":rows}
    q.output.write_text(json.dumps(book,separators=(",",":"))+"\n")
    print({k:v for k,v in book.items() if k!="entries"},"positions",len(rows),
          "distinct sharp choices",sum(r['move']!=r['sharp_move'] for r in rows),flush=True)

if __name__=="__main__":main()
