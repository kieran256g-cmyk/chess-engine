"""UCI parity, independent forcing test packs, and optional paired games."""
import argparse
import json
from pathlib import Path
import subprocess
import chess
import chess.engine
import numpy as np
from teacher_data import load
from train_value_head import approx_table,matrix,pred
from teacher_arena import run
from bench_value_head import paired_ci

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"accuracy-results"

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary",type=Path)
    p.add_argument("--games",action="store_true")
    p.add_argument("--jobs",type=int,default=3,choices=range(1,5))
    p.add_argument("--ms",type=int,default=30)
    a=p.parse_args()
    binary=str(a.binary.resolve())
    fresh=load(OUT/"fresh-forcing-test.json.gz"); pp=load(OUT/"forcing-pairs-test.json.gz")["rows"]
    rows=fresh["rows"]+[r[k] for r in pp for k in ("good","bad")]
    table=approx_table(json.loads((ROOT/"model/teacher-quiet.json").read_text()))
    block=matrix(rows,table)
    actual={}
    for tag,path in (("incumbent","config.json"),("forcing","neural-value-forcing.json")):
        cfg=json.loads((ROOT/path).read_text())
        cfg.pop("opening_book",None)
        for k in ("position_model","value_head"):
            cfg[k]=str(ROOT/cfg[k])
        arena=OUT/f"arena-{tag}.json"
        arena.write_text(json.dumps(cfg)+"\n")
        model=json.loads(Path(cfg["value_head"]).read_text())
        params=[np.array(model["weights"],dtype=np.float32).T,np.array(model["bias"],dtype=np.float32),np.array(model["output"],dtype=np.float32)]
        uci="".join(f"position fen {r['fen']}\neval\n" for r in rows)+"quit\n"
        raw=subprocess.run([binary,"--config",str(arena)],input=uci,text=True,capture_output=True,check=True).stdout
        engine=np.array([int(line.split()[-1]) for line in raw.splitlines() if line.startswith("info string static_eval_cp")])
        assert engine.size==len(rows)
        engine=engine*block[0][:,1]
        predicted=block[1]+np.round(pred(block[0],params))
        assert max(abs(engine-predicted))<=1
        actual[tag]=engine
    n=len(fresh["rows"]); y=block[3][:n]
    before=abs(y-actual["incumbent"][:n]); after=abs(y-actual["forcing"][:n])
    metrics={"rust_python_parity":len(rows),"test_seed":fresh["seed"]}
    for tag,mask in (("all",np.ones(n,dtype=bool)),("within_150cp",abs(y)<=150)):
        metrics[tag]={"count":int(mask.sum()),"before":round(float(before[mask].mean()),2),
                      "after":round(float(after[mask].mean()),2),
                      "improvement_95pct_game_bootstrap_cp":paired_ci([(r["game"],float(x-z)) for r,x,z,s in zip(rows,before,after,mask) if s])}
    target=np.sign(block[3][n::2]-block[3][n+1::2])
    for tag,values in actual.items():
        metrics[tag+"_correct_pairs"]=int(np.sum((values[n::2]-values[n+1::2])*target>0))
    metrics["pair_count"]=len(target)
    audit=json.loads((ROOT/"next-results/native-only-loss.json").read_text())
    critical=[r for r in audit["critical_moves"] if r["move"] in (27,29,30)]
    metrics["single_loss_regression_only"]={}
    for tag in ("incumbent","forcing"):
        with chess.engine.SimpleEngine.popen_uci([binary,"--config",str(OUT/f"arena-{tag}.json")]) as e:
            lst=[]
            for r in critical:
                b=chess.Board(r["fen"])
                x=e.analyse(b,chess.engine.Limit(depth=6),game=object())
                lst.append({"turn":r["move"],"played":b.san(x["pv"][0]),"teacher":r["deep_best"]["move"]})
            metrics["single_loss_regression_only"][tag]=lst
    (OUT/"rust-forcing-round.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(metrics,flush=True)
    if a.games:
        # By construction the holdout pack's arena games are distinct from
        # the teacher-labelled static and forcing-test games.
        run(binary,OUT,("forcing","incumbent"),"forcing-vs-incumbent",
            fresh["arena"],a.jobs,a.ms,145)
if __name__=="__main__":
    main()
