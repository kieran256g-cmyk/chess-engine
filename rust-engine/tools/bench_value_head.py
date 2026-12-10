"""Check Python/Rust parity, held-out accuracy, and paired timed gameplay."""
import argparse
import json
from pathlib import Path
import subprocess

import chess
import chess.engine
import numpy as np
from teacher_arena import run
from teacher_data import load
from train_value_head import approx_table, extract, pred

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"accuracy-results"


def paired_ci(data):
    groups={}
    for gid, delta in data:
        groups.setdefault(gid,[]).append(delta)
    sums=np.asarray([(sum(v),len(v)) for v in groups.values()])
    rng=np.random.default_rng(1934)
    pulls=sums[rng.integers(len(sums),size=(10000,len(sums)))].sum(axis=1)
    return np.percentile(pulls[:,0]/pulls[:,1],[2.5,97.5]).round(2).tolist()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary",type=Path)
    p.add_argument("stockfish")
    p.add_argument("--jobs",type=int,default=6)
    p.add_argument("--ms",type=int,default=30)
    p.add_argument("--max-pairs",type=int,default=16)
    p.add_argument("--no-games",action="store_true")
    p.add_argument("--profile",default="neural-value")
    p.add_argument("--holdout",default="fresh.json.gz")
    p.add_argument("--tag")
    p.add_argument("--opponent",default="control",choices=["control","neural-value"])
    a=p.parse_args()
    mark=a.tag or ("balanced" if a.profile.endswith("-balanced") else "neural")
    hold=load(OUT/a.holdout)
    model=json.loads((ROOT/f"model/{a.profile}.json").read_text())
    table=approx_table(json.loads((ROOT/"model/teacher-quiet.json").read_text()))
    params=[np.asarray(model["weights"],dtype=np.float32).T,
            np.asarray(model["bias"],dtype=np.float32),np.asarray(model["output"],dtype=np.float32)]
    profiles=[(mark,f"{a.profile}.json"),("control","classic-value.json")]
    if a.opponent=="neural-value":
        profiles.append((a.opponent,"neural-value.json"))
    for name,file in profiles:
        cfg=json.loads((ROOT/file).read_text())
        for k in ("position_model","value_head"):
            if k in cfg:cfg[k]=str(ROOT/cfg[k])
        cfg.pop("opening_book",None)
        (OUT/f"arena-{name}.json").write_text(json.dumps(cfg)+"\n")
    # Send position/eval directly over UCI, across every frozen test board.
    actual={}
    for tag in ("control",mark):
        uci="".join(f"position fen {r['fen']}\neval\n" for r in hold["rows"])+"quit\n"
        raw=subprocess.run([str(a.binary.resolve()),"--config",str(OUT/f"arena-{tag}.json")],
                           input=uci,text=True,capture_output=True,check=True).stdout
        cp=[int(line.split()[-1]) for line in raw.splitlines() if line.startswith("info string static_eval_cp")]
        assert len(cp)==len(hold["rows"]),raw[:400]
        actual[tag]=cp
    rows=[]
    for i,r in enumerate(hold["rows"]):
        x,b,_=extract(r["fen"],table)
        correction=float(pred(x[None,:],params,model["gain"])[0])
        side=1 if chess.Board(r["fen"]).turn else -1
        expected=int(b)+int(np.sign(correction)*np.floor(abs(correction)+.5))
        old,cand=[side*actual[k][i] for k in ("control",mark)]
        assert abs(cand-expected)<=1 and old==int(b),(r["fen"],old,cand,expected)
        rows.append(dict(game=r["game"],truth=r["cp"],old=old,candidate=cand))
    old=np.array([abs(r["truth"]-r["old"]) for r in rows])
    new=np.array([abs(r["truth"]-r["candidate"]) for r in rows])
    summary={"positions":len(rows),"parity":len(rows),"baseline_mae_cp":round(float(old.mean()),2),
             "candidate_mae_cp":round(float(new.mean()),2),
             "mean_improvement_95_pct_game_bootstrap_cp":paired_ci([(r["game"], float(a-b))
                                                                    for r,a,b in zip(rows,old,new)]),
             "label_nodes":hold["nodes"], "test_seed":hold["seed"]}
    (OUT/("rust-accuracy.json" if mark=="neural" else f"rust-{mark}-accuracy.json")).write_text(json.dumps({"summary":summary,"rows":rows},indent=2)+"\n")
    print(summary,flush=True)
    if a.no_games:return
    # Use games withheld from both training and static testing.
    roster=[]
    with chess.engine.SimpleEngine.popen_uci(a.stockfish) as sf:
        for s in hold["arena"]:
            b=chess.Board(s["fen"])
            val=sf.analyse(b,chess.engine.Limit(nodes=11000))["score"].white().score(mate_score=5000)
            if abs(val)<=450:roster.append(s)
            if len(roster)==a.max_pairs:break
    assert len(roster)>=10, len(roster)
    run(str(a.binary.resolve()),OUT,(mark,a.opponent),f"{mark}-vs-{a.opponent}",roster,a.jobs,a.ms,185)


if __name__=="__main__":
    main()
