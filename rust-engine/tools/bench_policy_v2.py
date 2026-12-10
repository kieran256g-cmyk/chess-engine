"""Compare policies at equal time, with colour-swapped, unseen opening pairs."""
import argparse
import json
from pathlib import Path
import random
from teacher_data import key, load
from teacher_arena import run

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--pairs", type=int, default=16)
    p.add_argument("--ms", type=int, default=24)
    p.add_argument("--profile", default="policy-v2")
    a = p.parse_args()
    t, d = ROOT/"teacher-results", ROOT/"speed-results"
    rows = [r for f in ("training", "validation", "fresh-test") for r in load(t/f"{f}-labelled.json.gz")["rows"]]
    heldout = load(d/"king-distance-unseen.json.gz")["rows"]
    used = {key(r["fen"]) for r in rows + heldout + load(t/"quiet-training-leaves.json.gz")}
    heldout_games = {r["game"] for r in heldout}
    # Avoid positions previously used for tuning as well as their game IDs.
    old = set()
    for f in list(ROOT.glob("*results/*.json")) + list(ROOT.glob("cache-activity-confirmation/*.json")):
        x = json.loads(f.read_text())
        if isinstance(x,dict):
            old.update(key(r["fen"]) for r in x.get("starts",[]) if isinstance(r,dict) and "fen" in r)
    games = list(load(t/"confirmation-games.json.gz")["games"])
    rng = random.Random(1105723)
    rng.shuffle(games)
    assert not (heldout_games & {g["id"] for g in games[len(games)//2:]})
    import chess
    roster=[]
    for g in games[len(games)//2:]:
        n=min(len(g["moves"])-1,rng.choice([8,10,12,14,16]))
        if n<8:continue
        b=chess.Board(); sequence=g["moves"][:n]
        for m in sequence:b.push_uci(m)
        k=key(b.fen())
        if k in used or k in old or b.is_game_over():continue
        used.add(k);roster.append(dict(id=g["id"],line=sequence,fen=b.fen()))
        if len(roster)==a.pairs:break
    if len(roster)!=a.pairs:raise ValueError(f"Only {len(roster)} fresh pairs")
    for label, name in [(a.profile, a.profile+".json"), ("before", "config.json")]:
        cfg=json.loads((ROOT/name).read_text())
        # Replay identical starts and measure the search, not book overlap.
        for k in ("opening_book", "mate_detector", "mate_time_ms"):
            cfg.pop(k,None)
        for k in ("position_model","move_model"):
            if k in cfg:cfg[k]=str(ROOT/cfg[k])
        (d/f"arena-{label}.json").write_text(json.dumps(cfg))
    run(str(a.binary.resolve()),d,(a.profile,"before"),a.profile+"-same-time",
        roster,a.jobs,a.ms,180)


if __name__ == "__main__":
    main()
