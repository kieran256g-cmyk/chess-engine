"""Export frozen train/dev/test inputs for a GPU head with White-POV targets."""
import json
import random
from pathlib import Path
import numpy as np
from teacher_data import load,key
from train_value_head import approx_table,matrix

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"accuracy-results"
DEST=OUT/"cuda-split"
DEST.mkdir(exist_ok=True)
read=lambda stem:load(OUT/f"{stem}.json.gz")["rows"]
tab=approx_table(json.loads((ROOT/"model/teacher-quiet.json").read_text()))
normal=read("fresh-forcing-training")
pairs=read("forcing-pairs-training")
games=sorted({r["game"] for r in pairs})
random.Random(12124116).shuffle(games)
dev_ids=set(games[:max(len(games)//3,5)])
plain_tr=[r for r in normal if r["game"] not in dev_ids]
plain_tr.extend(read("fresh-sound-training"))
plain_tr.extend(load(ROOT/"teacher-results/quiet-training-leaves.json.gz"))
generic=load(ROOT/"teacher-results/training-labelled.json.gz")["rows"]
random.Random(3464231).shuffle(generic)
plain_tr.extend(generic[:2200])
sets={"train":plain_tr,"dev":[r for r in normal if r["game"] in dev_ids],"test":read("fresh-forcing-test")}
pair_sets={"train":[r for r in pairs if r["game"] not in dev_ids],"dev":[r for r in pairs if r["game"] in dev_ids],"test":read("forcing-pairs-test")}
for tag,rs in pair_sets.items():
    sets[tag].extend({**r[k],"game":r["game"],"pair":i,"member":k}
                     for i,r in enumerate(rs) for k in ("good","bad"))
for tag,rs in sets.items():
    seen=set()
    sets[tag]=[r for r in rs if key(r["fen"]) not in seen and not seen.add(key(r["fen"]))]
for a,b in (("train","dev"),("train","test"),("dev","test")):
    assert {r["game"] for r in sets[a]}.isdisjoint({r["game"] for r in sets[b]})
    assert {key(r["fen"]) for r in sets[a]}.isdisjoint({key(r["fen"]) for r in sets[b]})
meta={}
for tag,rs in sets.items():
    x,base,phase,y=matrix(rs,tab)
    # Default CSV is 32 pre-normalized inputs + 1 uncapped White-POV target.
    raw=np.column_stack([x,(y-base)/300])
    np.savetxt(DEST/f"{tag}.csv",raw,delimiter=",",fmt="%.8g")
    rec=[{"fen":r["fen"],"game":r["game"],"base_white_cp":int(base[i]),"teacher_white_cp":int(y[i]),
          **({k:r[k] for k in ("pair","member")} if "pair" in r else {})} for i,r in enumerate(rs)]
    (DEST/f"{tag}-records.json").write_text(json.dumps(rec,separators=(",",":"))+"\n")
    meta[tag]={"records":len(rs),"near_equal":int(np.sum(abs(y)<=150)),
               "distinct_games":len({r["game"] for r in rs})}
(DEST/"manifest.json").write_text(json.dumps({"inputs":"exact train_value_head.extract normalized White POV; x1=White-to-move +1 or -1; x2 is phase; all other features except x2 can flip",
    "target":"(Stockfish White cp - original piece-square model White cp)/300, unbounded in exporter; train Huber or clip as desired",
    "network":"z=clamp(x W + bias,0,3)-clamp((x*SIGN) W + bias,0,3); SIGN[2]=1, others -1; residual_cp=clip(round(300*(z@out)),-360,360)",
    "records":meta},indent=2)+"\n")
print(meta,flush=True)
