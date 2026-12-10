"""Independent validation of calibrated score inference and optional paired play."""
import argparse
import json
from pathlib import Path
import subprocess
import chess
import chess.engine
import numpy as np
from teacher_arena import run
from teacher_data import load
from train_value_calibration import features, data, gating
from train_value_head import approx_table
from bench_value_head import paired_ci

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"accuracy-results"

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary",type=Path)
    p.add_argument("--stockfish")
    p.add_argument("--jobs",type=int,default=4)
    p.add_argument("--ms",type=int,default=35)
    p.add_argument("--gated",action="store_true")
    p.add_argument("--mixed",action="store_true",help="Evaluate the separate mixed-play holdout")
    a=p.parse_args()
    tag = "calibration-gated" if a.gated else "calibration"
    prof = "neural-value-calibrated-gated" if a.gated else "neural-value-calibrated"
    hold = "fresh-calibration-balance" if a.gated else "fresh-calibration"
    if a.mixed:
        hold="fresh-calibration-mixed"
        tag += "-mixed"
    blob=load(OUT/f"{hold}.json.gz")
    m=json.loads((ROOT/f"model/{prof}.json").read_text())
    tab=approx_table(json.loads((ROOT/"model/teacher-quiet.json").read_text()))
    nn=[np.asarray(m["weights"],dtype=np.float32).T,np.asarray(m["bias"],dtype=np.float32),np.asarray(m["output"],dtype=np.float32)]
    d=data([hold],tab,nn)
    predictions=d[1]+np.round(np.clip((features(d,1)@m["calibration"])*gating(d,m.get("calibration_gate")),-160,160))
    actual={}
    for name,cfg in (("incumbent","neural-value-sound.json"),("calibrated",f"{prof}.json")):
        c=json.loads((ROOT/cfg).read_text())
        c.pop("opening_book",None)
        for k in ("position_model","value_head"):
            c[k]=str(ROOT/c[k])
        path=OUT/f"arena-{name}.json"
        path.write_text(json.dumps(c)+"\n")
        uci="".join(f"position fen {r['fen']}\neval\n" for r in blob["rows"])+"quit\n"
        raw=subprocess.run([str(a.binary.resolve()),"--config",str(path)],
                           input=uci,text=True,capture_output=True,check=True).stdout
        score=[int(line.split()[-1]) for line in raw.splitlines() if line.startswith("info string static_eval_cp")]
        assert len(score)==len(blob["rows"])
        actual[name]=np.asarray(score)*d[0][:,1]
    parity=int(np.sum(abs(actual["calibrated"]-predictions)<=1))
    assert parity==len(blob["rows"]) and max(abs(actual["incumbent"]-d[1]))<=1
    old=abs(d[3]-actual["incumbent"])
    new=abs(d[3]-actual["calibrated"])
    summary={"positions":len(old),"python_rust_parity":parity,"test_seed":blob["seed"]}
    for name, subset in (("all",np.ones(len(old),dtype=bool)),("near",abs(d[3])<=150)):
        summary[name]={"positions":int(sum(subset)),"incumbent":round(float(old[subset].mean()),2),
                       "candidate":round(float(new[subset].mean()),2),
                       "improvement_95pct_game_bootstrap":paired_ci([(r["game"],float(a-b)) for r,a,b,s in zip(blob["rows"],old,new,subset) if s])}
    (OUT/f"rust-{tag}.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary,flush=True)
    if a.stockfish:
        with chess.engine.SimpleEngine.popen_uci(a.stockfish) as sf:
            roster=[]
            for row in blob["arena"]:
                b=chess.Board(row["fen"])
                cp=sf.analyse(b,chess.engine.Limit(nodes=14000))["score"].white().score(mate_score=6000)
                if abs(cp)<375:
                    roster.append(row)
        run(str(a.binary.resolve()),OUT,("calibrated","incumbent"),f"{tag}-vs-incumbent",roster,a.jobs,a.ms,140)

if __name__=="__main__":
    main()
