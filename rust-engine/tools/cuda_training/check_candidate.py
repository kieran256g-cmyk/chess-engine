"""Verify a GPU-trained head in the CPU engine on a frozen, untouched split."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

ROOT=Path(__file__).resolve().parents[2]


def cpu_predictions(model, inputs, base):
    w=np.array(model["weights"],dtype=np.float32).T
    bias=np.array(model["bias"],dtype=np.float32)
    out=np.array(model["output"],dtype=np.float32)
    sign=np.full(inputs.shape[1],-1,dtype=np.float32)
    sign[2]=1.
    plus=np.clip(inputs@w+bias,0,3)
    minus=np.clip((inputs*sign)@w+bias,0,3)
    residual=(plus-minus)@out*model["gain"]*300
    return base+np.sign(residual)*np.floor(np.abs(np.clip(residual,-360,360))+.5)


def rust_predictions(binary, head, records):
    base=json.loads((ROOT/"neural-value-sound.json").read_text())
    base.pop("opening_book",None)
    base["position_model"]=str(ROOT/base["position_model"])
    base["value_head"]=str(head)
    command="".join(f"position fen {record['fen']}\neval\n" for record in records)+"quit\n"
    with tempfile.TemporaryDirectory() as tmp:
        config=Path(tmp)/"gpu-trained-verification.json"
        config.write_text(json.dumps(base))
        r=subprocess.run([str(binary),"--config",str(config)],input=command,text=True,
                         capture_output=True,check=True,timeout=30)
    found=[int(line.split()[-1]) for line in r.stdout.splitlines()
           if line.startswith("info string static_eval_cp")]
    if len(found)!=len(records):
        raise ValueError(f"Rust reported {len(found)}/{len(records)}: {r.stdout[:500]}")
    white=np.array([1 if row["fen"].split()[1]=="w" else -1 for row in records])
    return white*np.array(found)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("split",type=Path)
    ap.add_argument("candidate",type=Path)
    ap.add_argument("binary",type=Path)
    ap.add_argument("report",type=Path)
    args=ap.parse_args()
    inc=ROOT/"model/neural-value-sound.json"
    candidate=args.candidate.resolve()
    records=json.loads((args.split/"test-records.json").read_text())
    x=np.loadtxt(args.split/"test.csv",delimiter=",",dtype=np.float32)
    base=np.array([r["base_white_cp"] for r in records])
    target=np.array([r["teacher_white_cp"] for r in records])
    assert x.shape==(len(records),33) and np.max(np.abs(x[:,32]-(target-base)/300))<1e-6
    metrics={}
    row_parts={}
    for j,r in enumerate(records):
        pair=r.get("pair")
        if pair is not None:
            row_parts.setdefault(str(pair),{})[r["member"]]=j
    static=np.array([j for j,row in enumerate(records) if row.get("pair") is None])
    assert len(static)>0
    for label,head in (("incumbent",inc),("candidate",candidate)):
        model=json.loads(head.read_text())
        predicted=cpu_predictions(model,x[:,:32],base)
        rust=rust_predictions(args.binary.resolve(),head,records)
        max_diff=float(np.max(np.abs(rust-predicted)))
        assert max_diff<=1,(label,max_diff)
        loss=np.abs(target-rust)
        near=static[np.abs(target[static])<=150]
        ranks=[]
        for pair in row_parts.values():
            if set(pair)!={"good","bad"}:
                continue
            good,bad=pair["good"],pair["bad"]
            teacher=target[good]-target[bad]
            if teacher!=0:
                ranks.append(np.sign(rust[good]-rust[bad])==np.sign(teacher))
        metrics[label]={"static_positions":len(static),"mae_cp":round(float(loss[static].mean()),2),
                        "near_equal_positions":len(near),"near_equal_mae_cp":round(float(loss[near].mean()),2),
                        "pairs":len(ranks),"pairs_correct":int(sum(ranks)),"max_rust_diff_cp":max_diff}
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(metrics,indent=2)+"\n")
    print(json.dumps(metrics,indent=2))


if __name__=="__main__":
    main()
