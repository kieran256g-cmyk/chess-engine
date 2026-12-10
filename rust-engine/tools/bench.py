"""Play both colours from fixed openings; compare Rust with the original Python search."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib
import json
from pathlib import Path
import sys
import time

import chess
import chess.engine
import chess.pgn

OPENINGS = (
    "e4 e5 Nf3 Nc6 Bb5 a6",
    "d4 d5 c4 e6 Nc3 Nf6",
    "e4 c5 Nf3 d6 d4 cxd4",
    "d4 Nf6 c4 g6 Nc3 Bg7",
    "c4 e5 Nc3 Nf6 g3 d5",
    "e4 e6 d4 d5 Nc3 Nf6",
)


def game(job):
    args, variant, level, n, color = job
    eng = None
    base = None
    if variant == "Rust":
        cmd = [args.rust] + (["--config", args.rust_config] if args.rust_config else [])
        eng = chess.engine.SimpleEngine.popen_uci(cmd)
    else:
        sys.path.insert(0,str(Path(args.baseline).resolve()))
        base=importlib.import_module("search")
    try:
        with chess.engine.SimpleEngine.popen_uci(args.stockfish) as sf:
            sf.configure({"Threads": 1, "Hash": 16, **(
                {"UCI_Elo": level, "UCI_LimitStrength": True, "Move Overhead": 0}
                if args.elo else {"Skill Level": level, "UCI_LimitStrength": False}
            )})
            setup = OPENINGS[n]
            b = chess.Board()
            for san in setup.split():
                b.push_san(san)
            duration, count = 0., 0
            for _ in range(args.max_plies):
                if b.outcome(claim_draw=True) is not None:
                    break
                if b.turn != color:
                    move = sf.play(b, (chess.engine.Limit(time=args.ms/1000.) if args.elo else chess.engine.Limit(depth=max(6,level+2)))).move
                else:
                    t = time.perf_counter()
                    if eng:
                        move = eng.play(b, chess.engine.Limit(time=args.ms/1000.)).move
                    else:
                        deadline = t + args.ms / 1000.
                        def stop(): return time.perf_counter() >= deadline
                        move = next(iter(b.legal_moves))
                        for depth in range(1, 33):
                            attempt = base.find_best_move(b, depth, should_stop=stop)
                            if stop():
                                break
                            move = attempt
                    duration += time.perf_counter() - t
                    count += 1
                if move not in b.legal_moves:
                    raise RuntimeError(f"{variant} or Stockfish returned illegal move {move}")
                b.push(move)
            outcome = b.outcome(claim_draw=True)
            result = ("unfinished" if outcome is None else "draw" if outcome.winner is None
                      else "win" if outcome.winner == color else "loss")
            pgn=chess.pgn.Game.from_board(b)
            pgn.headers["Result"] = outcome.result() if outcome else "*"
            opponent=f"Stockfish {'Elo' if args.elo else 'Skill'} {level}"
            pgn.headers["White"] = variant if color else opponent
            pgn.headers["Black"] = variant if not color else opponent
            pgn.headers["Event"] = f"{args.ms}ms ladder; {setup}"
            return {"engine":variant,"level":level,"opening":setup,"color":"white" if color else "black",
                    "result":result,"termination":outcome.termination.name if outcome else "PLY_CAP",
                    "mean_ms":round(duration*1000/max(count,1),2),"plies":len(b.move_stack),
                    "pgn":str(pgn)}
    finally:
        if eng:
            eng.quit()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rust", required=True)
    p.add_argument("--rust-config", help="Pass a custom JSON config to the Rust engine")
    p.add_argument("--baseline", required=True)
    p.add_argument("--stockfish", required=True)
    p.add_argument("--out", type=Path, default=Path("benchmark"))
    p.add_argument("--ms", type=int, default=40)
    p.add_argument("--openings", type=int, choices=range(1,len(OPENINGS)+1), default=3)
    p.add_argument("--max-level", type=int, choices=range(21), default=4)
    p.add_argument("--min-level", type=int, choices=range(21), default=0)
    p.add_argument("--max-plies", type=int, default=140)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--elo", nargs="+", type=int, help="Use Stockfish UCI_Elo instead of Skill Level")
    p.add_argument("--rust-only", action="store_true")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    with chess.engine.SimpleEngine.popen_uci(a.stockfish) as sf:
        name = sf.id["name"]
    print(name, flush=True)
    variants = ("Rust",) if a.elo or a.rust_only else ("Python","Rust")
    for level in a.elo or range(a.min_level,a.max_level+1):
        jobs=[(a,v,level,n,c) for v in variants
              for n in range(a.openings) for c in (chess.WHITE,chess.BLACK)]
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            rows=list(pool.map(game,jobs))
        tag = "elo" if a.elo else "level"
        (a.out/f"{tag}-{level}.pgn").write_text("\n\n".join(r.pop("pgn") for r in rows)+"\n")
        (a.out/f"{tag}-{level}.json").write_text(json.dumps({"stockfish":name,
            "move_budget_ms":a.ms,"games":rows},indent=2)+"\n")
        print("Level", level, {v: {s:sum(r["engine"]==v and r["result"]==s for r in rows)
              for s in ("win","draw","loss","unfinished")} for v in variants},flush=True)
        # A rung with no Rust wins is tested, not passed. Do not skip it.
        if not a.elo and not any(r["engine"]=="Rust" and r["result"]=="win" for r in rows):
            break


if __name__=="__main__":
    main()
