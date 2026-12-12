import concurrent.futures as cf
import copy
import json
import random
import statistics as st
import sys
import time
from contextlib import ExitStack
from pathlib import Path

G = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).with_name("packages")))
import chess
import chess.engine as eng
import chess.pgn

C = G/"Candidate-afe81d7"
S = G.parent/"Stockfish"/"stockfish"/"stockfish-windows-x86-64-universal.exe"
BASE = G/"runs"/"full-20261212-184304-e18f1a"
OUT = G/"Agent-Change-Evaluation"
NAME = "Kieran Rust afe81d7"
cfg = json.loads((C/"match-config.json").read_text())
prior = {"null_move_pruning":False,"selective_pruning":False,"pvs":False}
profiles={}
for name in ("current","old_placement","no_endgame","no_new_search","old_table","all_reverted"):
    conf=copy.deepcopy(cfg)
    if name in ("old_placement","all_reverted"):
        conf["position_model"]="model/teacher-quiet.json"
    if name in ("no_endgame","all_reverted"):
        conf["evaluation"]["endgame_conversion"]=False
    if name in ("no_new_search","all_reverted"):
        conf.update(prior)
    if name in ("old_table","all_reverted"):
        conf["transposition_entries"]=131072
    conf["use_opening_book"]=False
    f=OUT/(name+".json")
    # Config files resolve relative assets from their own location.
    for key,val in conf.items():
        if isinstance(val,str) and (val.startswith("model/") or val.startswith("opening/")):
            conf[key]=str(C/val)
    f.write_text(json.dumps(conf,indent=2),encoding="utf8")
    profiles[name]=f

def positions():
    rng=random.Random(18452)
    seen=set()
    out=[]
    for opponent in ("wyldchess","blunder","stockfish-limited"):
        with (BASE/(opponent+".pgn")).open(encoding="utf-8-sig") as f:
            games=[]
            while game:=chess.pgn.read_game(f):
                games.append(game)
        rng.shuffle(games)
        n=0
        for game in games:
            white=game.headers["White"]==NAME
            when=(12,20,28)[n%3]
            ply=2*(when-1)+(not white)
            node=next((node for node in game.mainline() if node.ply()==ply),None)
            b=node.board() if node else None
            if b is None or b.is_game_over() or b.fen() in seen:
                continue
            seen.add(b.fen())
            out.append((opponent,when,b.fen()))
            n+=1
            if n==12:
                break
    return out

def measure(chunk):
    output=[]
    with ExitStack() as stack:
        e={p:stack.enter_context(eng.SimpleEngine.popen_uci([str(C/"kieran-chess.exe"),"--config",str(path)],cwd=str(C))) for p,path in profiles.items()}
        teacher=stack.enter_context(eng.SimpleEngine.popen_uci(str(S),cwd=str(S.parent)))
        teacher.configure({"Threads":1,"Hash":32})
        for opponent,when,fen in chunk:
            b=chess.Board(fen)
            current={}
            for p,engine in e.items():
                stages={}
                for stage,limit in (("depth7",eng.Limit(depth=7)),("120ms",eng.Limit(time=.12))):
                    t=time.perf_counter()
                    q=engine.play(b,limit,game=object(),info=eng.INFO_ALL)
                    if q.move not in b.legal_moves:
                        raise ValueError(f"Illegal/no move in {p}: {q.move}")
                    stages[stage]={"move":q.move.uci(),"wall_ms":(time.perf_counter()-t)*1000,"nodes":q.info.get("nodes"),"depth":q.info.get("depth")}
                current[p]=stages
            gid=object()
            best=teacher.analyse(b,eng.Limit(depth=16),game=gid)
            best_move=best["pv"][0]
            # Score each distinct played move after it is made, from the original player's point of view.
            all_moves=sorted({v["120ms"]["move"] for v in current.values()}|{best_move.uci()})
            scores={}
            for move in all_moves:
                after=b.copy()
                after.push_uci(move)
                scores[move]=teacher.analyse(after,eng.Limit(depth=15),game=gid)["score"].pov(b.turn).score(mate_score=2500)
            bestscore=max(scores.values())
            for v in current.values():
                v["120ms"]["regret_cp"]=bestscore-scores[v["120ms"]["move"]]
            output.append({"opponent":opponent,"move_number":when,"fen":fen,"reference":best_move.uci(),"scores":scores,"profiles":current})
    return output

if __name__=="__main__":
    ps=positions()
    if len(ps)!=36:
        raise ValueError(len(ps))
    print(f"Isolating {len(profiles)} profiles on {len(ps)} held-out positions.",flush=True)
    chunks=[ps[i::4] for i in range(4)]
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        output=[row for batch in pool.map(measure,chunks) for row in batch]
    report={}
    for p in profiles:
        fv=[r["profiles"][p]["depth7"] for r in output]
        tv=[r["profiles"][p]["120ms"] for r in output]
        regrets=[x["regret_cp"] for x in tv]
        report[p]={"median_depth7_ms":round(st.median(x["wall_ms"] for x in fv),1),
                   "median_depth7_nodes":round(st.median(x["nodes"] for x in fv if x["nodes"] is not None)),
                   "median_120ms_depth":st.median(x["depth"] for x in tv if x["depth"] is not None),
                   "median_regret_cp":round(st.median(regrets),1),"mean_regret_cp":round(st.mean(regrets),1),
                   "mistakes_100cp":sum(x>=100 for x in regrets),
                   "moves_changed_vs_current":sum(r["profiles"][p]["120ms"]["move"]!=r["profiles"]["current"]["120ms"]["move"] for r in output),
                   "fewer_cp_vs_current":sum(r["profiles"][p]["120ms"]["regret_cp"]<r["profiles"]["current"]["120ms"]["regret_cp"] for r in output),
                   "more_cp_vs_current":sum(r["profiles"][p]["120ms"]["regret_cp"]>r["profiles"]["current"]["120ms"]["regret_cp"] for r in output)}
    payload={"n":len(output),"build":"afe81d7","teacher":"Stockfish 19 depth 16 to identify a reference move, depth 15 after each move","report":report,"positions":output}
    (OUT/"ablation-report.json").write_text(json.dumps(payload,indent=2),encoding="utf8")
    print(json.dumps(report,indent=2),flush=True)
