"""Self-play, train one challenger, and promote only with >60% outright wins."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from itertools import count
from pathlib import Path
import random
import shutil
import subprocess
import sys

import chess
import chess.engine
import chess.pgn

from selfplay_fit import fit_archive

ROOT=Path(__file__).resolve().parents[1]
ARENA=(
    "", "e4 e5 Nf3 Nc6 Bb5 a6", "e4 e5 Nf3 Nc6 Bc4 Nf6", "e4 e5 Nf3 Nc6 d4 exd4",
    "e4 e5 f4 exf4 Nf3 d6", "e4 c5 Nf3 d6 d4 cxd4", "e4 c5 Nc3 Nc6 g3 g6",
    "e4 c5 c3 Nf6 e5 Nd5", "e4 c6 d4 d5 Nc3 dxe4", "e4 c6 d4 d5 e5 Bf5",
    "e4 e6 d4 d5 Nc3 Nf6", "e4 e6 d4 d5 exd5 exd5", "e4 d5 exd5 Qxd5 Nc3 Qa5",
    "e4 d6 d4 Nf6 Nc3 g6", "e4 Nf6 e5 Nd5 d4 d6", "d4 d5 c4 c6 Nc3 Nf6",
    "d4 d5 c4 e6 Nc3 Nf6", "d4 Nf6 c4 e6 Nc3 Bb4", "d4 Nf6 c4 g6 Nc3 Bg7",
    "d4 Nf6 c4 g6 Nc3 d5", "d4 Nf6 c4 e6 Nf3 b6", "d4 f5 g3 Nf6 Bg2 g6",
    "d4 Nf6 Nf3 g6 Bf4 Bg7", "c4 e5 Nc3 Nf6 g3 d5", "c4 Nf6 Nc3 e5 Nf3 Nc6",
    "Nf3 d5 g3 Nf6 Bg2 c5", "b3 d5 Bb2 Nf6 e3 e6", "e4 e5 Nc3 Nf6 f4 d5",
    "d4 d5 c4 dxc4 Nf3 Nf6", "d4 Nf6 c4 c5 d5 e6", "e4 c5 Nf3 Nc6 Bb5 g6",
    "e4 g6 d4 Bg7 Nf3 d6",
)


def arena(job):
    binary, champion, challenger, i, color, depth, cap, ply_extra = job
    opening=ARENA[i]
    b=chess.Board()
    for san in opening.split():
        b.push_san(san)
    if ply_extra:
        rng=random.Random(ply_extra)
        for _ in range(2):
            b.push(rng.choice(list(b.legal_moves)))
    token = object()
    command = [binary, "--depth", str(depth), "--config"]
    with (
        chess.engine.SimpleEngine.popen_uci([*command, champion]) as old,
        chess.engine.SimpleEngine.popen_uci([*command, challenger]) as new,
    ):
        for _ in range(cap):
            if b.outcome(claim_draw=True):
                break
            eng = new if b.turn == color else old
            move = eng.play(b, chess.engine.Limit(), game=token).move
            if move not in b.legal_moves:
                raise RuntimeError(f"Illegal arena move: {move}")
            b.push(move)
    status=b.outcome(claim_draw=True)
    outcome="unfinished" if status is None else ("draw" if status.winner is None else
                                                "win" if status.winner==color else "loss")
    pgn=chess.pgn.Game.from_board(b)
    pgn.headers["Result"]=status.result() if status else "*"
    pgn.headers["White"]="Challenger" if color else "Champion"
    pgn.headers["Black"]="Champion" if color else "Challenger"
    pgn.headers["Event"]=f"Self-play evaluator promotion, depth {depth}, opening pair {i+1}"
    return {"pair":i+1,"challenger_color":"white" if color else "black","result":outcome,
            "reason":status.termination.name if status else "PLY_CAP","pgn":str(pgn)}


def call(*args):
    subprocess.run([sys.executable,*map(str,args)],check=True)


def save_json(path, data):
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    staged.replace(path)


def snapshot(args, out):
    """Freeze the profile and its model files for both sides of every match."""
    path = (args.config or ROOT / "config.json").resolve()
    profile = json.loads(path.read_text(encoding="utf-8-sig"))
    options = profile.get("evaluation", {})
    if args.nnue is not None:
        options["nnue"] = args.nnue
        profile["evaluation"] = options
    if not options.get("tuned_weights", True) and not options.get("nnue", False):
        raise SystemExit("Enable tuned_weights or nnue to train a challenger.")
    if args.depth is not None:
        profile["depth"] = args.depth
    profile.setdefault("depth", 4)
    start = args.starting_model or path.parent / (profile.get("position_model") or ROOT / "model/position.json")
    current = out / "champion-00.json"
    base = json.loads(start.read_bytes())
    if options.get("nnue") and "selfplay_nnue" not in base:
        base["selfplay_nnue"] = json.loads((ROOT.parent / "nnue.json").read_bytes())
    save_json(current, base)
    if args.starting_model and not args.config and base["version"] != 1:
        # The bundled value head requires a version 1 base.
        profile["use_value_head"] = False
    assets = out / "assets"
    assets.mkdir()
    for key in ("move_model", "tactical_model", "opening_book", "value_head",
                "activity_eval", "threat_eval", "mate_detector"):
        if profile.get(key):
            source = path.parent / profile[key]
            if source.is_file():
                target = assets / f"{key}.json"
                shutil.copyfile(source, target)
                profile[key] = target.relative_to(out).as_posix()
            else:
                profile[key] = str(source.resolve())
    return profile, current


def config(path, weights, profile):
    save_json(path, {**profile, "position_model": weights.name})


def promote(wins, completed):
    return completed>0 and wins*5>completed*3


def select_strongest(incumbent, candidate, wins, losses, completed):
    # Draws count in the win-rate denominator, but cancel for comparing
    # head-to-head scores. With insufficient completed games, retain incumbent.
    return candidate if completed >= 32 and wins > losses else incumbent


def matches(binary, champion, challenger, depth, pairs, generation, workers):
    order = list(range(len(ARENA)))
    random.Random(1531 + generation).shuffle(order)

    def schedule(indices, cap):
        return [(str(binary), str(champion), str(challenger), i, color, depth, cap, 0)
                for i in indices for color in (chess.WHITE, chess.BLACK)]

    jobs = schedule(order[:pairs], 220)
    print(f"Round {generation}: testing {len(jobs)} games", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(arena, jobs))
        if sum(r["result"] != "unfinished" for r in rows) < 32:
            unfinished = [i for i, r in enumerate(rows) if r["result"] == "unfinished"]
            retry = [(*jobs[i][:6], 320, 0) for i in unfinished]
            for i, new in zip(unfinished, pool.map(arena, retry)):
                rows[i] = new
            rows.extend(pool.map(arena, schedule(order[pairs:], 320)))
    return rows


def limit_cpu():
    """Restrict this controller before it starts workers or engines."""
    if sys.platform != "win32":
        return None
    import ctypes as ct
    raw = os.environ.get("CHESS_CPU_PERCENT", "20")
    percent = int(raw) if raw.isdecimal() and int(raw) <= 100 else 20
    if not percent:
        return None
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    process = ct.c_void_p(-1)
    allowed, system = ct.c_size_t(), ct.c_size_t()
    if not kernel.GetProcessAffinityMask(process, ct.byref(allowed), ct.byref(system)):
        raise ct.WinError(ct.get_last_error())
    budget = max(1, system.value.bit_count() * percent // 100)
    mask = allowed.value
    while mask.bit_count() > budget:
        mask ^= 1 << (mask.bit_length() - 1)
    if not kernel.SetProcessAffinityMask(process, ct.c_size_t(mask)):
        raise ct.WinError(ct.get_last_error())
    return mask.bit_count()


def main():
    budget = limit_cpu()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, help="Rust profile (defaults to rust-engine/config.json)")
    parser.add_argument("--nnue", action=argparse.BooleanOptionalAction, help="Override evaluation.nnue")
    parser.add_argument("--starting-model", type=Path)
    parser.add_argument("--initial-games", type=Path)
    parser.add_argument("--games", type=int, default=216)
    parser.add_argument("--jobs", type=int, default=7)
    parser.add_argument("--depth", type=int, help="Override profile depth for both collection and matches")
    parser.add_argument("--pairs", type=int, choices=range(16, 33), default=24)
    parser.add_argument("--max-rounds", type=int, help="Stop after at most this many rounds")
    args = parser.parse_args()
    if budget:
        args.jobs = min(args.jobs, budget)
    if args.depth is not None and not 1 <= args.depth <= 32:
        parser.error("depth must be 1–32")
    if args.jobs < 1 or args.games < 1 or (args.max_rounds is not None and args.max_rounds < 1):
        parser.error("jobs, games and max-rounds must be positive")
    binary = args.binary.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("Choose an empty output directory to preserve previous runs.")
    profile, current = snapshot(args, out)
    depth = profile["depth"]
    summary = []
    for generation in count(1):
        name = f"round-{generation:02}"
        games = out / f"{name}-training.json.gz"
        old_config = out / f"{name}-champion-config.json"
        new_config = out / f"{name}-challenger-config.json"
        candidate = out / f"{name}-challenger.json"
        config(old_config, current, profile)
        if generation == 1 and args.initial_games:
            shutil.copyfile(args.initial_games, games)
        else:
            call(ROOT / "tools/selfplay_collect.py", binary, games, "--games", args.games,
                 "--jobs", args.jobs, "--seed", 87123 + generation * 8003, "--depth", depth,
                 "--max-plies", 155, "--config", old_config)
        training = fit_archive(binary, games, old_config, candidate)
        config(new_config, candidate, profile)
        rows = matches(binary, old_config, new_config, depth, args.pairs, generation, args.jobs)
        tally = Counter(r["result"] for r in rows)
        completed = tally["win"] + tally["draw"] + tally["loss"]
        passed = completed >= 32 and promote(tally["win"], completed)
        (out / f"{name}-arena.pgn").write_text(
            "\n\n".join(row.pop("pgn") for row in rows) + "\n", encoding="utf-8")
        save_json(out / f"{name}-arena.json", rows)
        entry = {
            "round": generation, "champion_before": current.name, "challenger": candidate.name,
            "wins": tally["win"], "draws": tally["draw"], "losses": tally["loss"],
            "unfinished": tally["unfinished"], "completed": completed,
            "win_pct": round(100 * tally["win"] / completed, 3) if completed else None,
            "promoted": passed, "stop_reason": None, "training": training,
        }
        if passed:
            current = out / f"champion-{generation:02}.json"
            shutil.copyfile(candidate, current)
            if generation == args.max_rounds:
                entry["stop_reason"] = "round limit"
        else:
            entry["stop_reason"] = "insufficient completed games" if completed < 32 else "did not exceed 60% wins"
        entry["champion_after"] = current.name
        if entry["stop_reason"]:
            strongest = select_strongest(current, candidate, tally["win"], tally["loss"], completed)
            entry["strongest_at_stop"] = strongest.name
            final = out / "final-strongest.json"
            shutil.copyfile(strongest, final)
            config(out / "final-config.json", final, profile)
        summary.append(entry)
        save_json(out / "summary.json", summary)
        print(json.dumps(entry), flush=True)
        if entry["stop_reason"]:
            return


if __name__ == "__main__":
    main()
