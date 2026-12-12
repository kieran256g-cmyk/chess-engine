import concurrent.futures as cf
import json
import random
from pathlib import Path
import sys
from contextlib import ExitStack
from collections import Counter

HERE=Path(__file__).resolve().parent
G=HERE.parents[1]
sys.path.insert(0,str(HERE/"packages"))
import chess
import chess.engine as eng

OUT=G/"NNUE-Retest-48dcc7d"
C=G/"Candidate-afe81d7"
S=G.parent/"Stockfish"/"stockfish"/"stockfish-windows-x86-64-universal.exe"

def test(cases):
    with ExitStack() as stack:
        ff=stack.enter_context(eng.SimpleEngine.popen_uci(str(S),cwd=str(S.parent)))
        ff.configure({"Threads":1,"Hash":16})
        profiles={p:stack.enter_context(eng.SimpleEngine.popen_uci([str(OUT/"source"/"rust-engine"/"target"/"release"/"kieran-chess.exe"),"--config",str(OUT/(p+".json"))],cwd=str(C))) for p in ("latest_nnue_off","latest_nnue_on")}
        result=[]
        for fen in cases:
            row={"fen":fen}
            for p,e in profiles.items():
                b=chess.Board(fen)
                attacker=b.turn
                game=object()
                for ply in range(80):
                    if b.is_game_over(claim_draw=True):
                        break
                    is_attack=b.turn==attacker
                    move=(e if is_attack else ff).play(b,eng.Limit(time=.02) if is_attack else eng.Limit(depth=8),game=game).move
                    b.push(move)
                outcome=b.outcome(claim_draw=True)
                row[p]= "mate" if outcome and outcome.winner==attacker else "draw" if outcome else "not converted in 40 turns"
                row[p+"_plies"]=b.ply()-chess.Board(fen).ply()
            result.append(row)
        return result

def create_cases():
    rng=random.Random(24512)
    cases=[]
    for piece in (chess.ROOK,chess.QUEEN):
        while len(cases)<(8 if piece==chess.ROOK else 16):
            a,b,c=rng.sample(range(64),3)
            pos=chess.Board(None)
            pos.set_piece_at(a,chess.Piece(chess.KING,chess.WHITE))
            pos.set_piece_at(b,chess.Piece(chess.KING,chess.BLACK))
            pos.set_piece_at(c,chess.Piece(piece,chess.WHITE))
            if not pos.is_valid() or pos.is_game_over() or chess.square_distance(b,c)<2:
                continue
            if len(cases)%2:
                pos=pos.mirror()
            cases.append(pos.fen())
    return cases

if __name__=="__main__":
    cases=create_cases()
    with cf.ThreadPoolExecutor(max_workers=4) as queue:
        rows=[r for sets in queue.map(test,[cases[i::4] for i in range(4)]) for r in sets]
    summary={p:dict(Counter(r[p] for r in rows)) for p in ("latest_nnue_off","latest_nnue_on")}
    payload={"conditions":"16 deterministic legal KQK/KRK positions, both colours; candidate 20 ms/move, Stockfish 19 depth 8 defense; stopped after 40 moves per side","summary":summary,"positions":rows}
    (OUT/"endgame-ablation.json").write_text(json.dumps(payload,indent=2),encoding="utf8")
    print(json.dumps(summary))

