"""Keep only a modest update that does not regress the known king-safety case."""
import argparse
import json
from pathlib import Path
import tempfile

import chess
import chess.engine
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", type=Path)
    a=p.parse_args()
    old=json.loads((ROOT/"model/neural-value-forcing.json").read_text())
    new=json.loads((ROOT/"model/neural-value-disagreement.json").read_text())
    key=next(r for r in json.loads((ROOT/"next-results/native-only-loss.json").read_text())["critical_moves"] if r["move"]==29)
    board=chess.Board(key["fen"])
    cfg=json.loads((ROOT/"neural-value-forcing.json").read_text())
    original=cfg.copy()
    cfg.pop("opening_book",None)
    cfg["position_model"]=str(ROOT/cfg["position_model"])
    checks=[]
    # A fixed rule, not tuned on the qualification games.
    for blend in (.5,.25,.125):
        m=old.copy()
        for name in ("weights","bias","output"):
            start=np.array(old[name]);final=np.array(new[name])
            m[name]=(start+blend*(final-start)).round(7).tolist()
        m["disagreement_blend"]=blend
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/"weights.json";f.write_text(json.dumps(m))
            c=Path(tmp)/"profile.json";c.write_text(json.dumps(cfg|{"value_head":str(f)}))
            with chess.engine.SimpleEngine.popen_uci([str(a.engine.resolve()),"--config",str(c)]) as engine:
                result=engine.play(board,chess.engine.Limit(depth=6)).move
        move=board.san(result)
        checks.append({"blend":blend,"move":move,"required":key["deep_best"]["move"]})
        if move==key["deep_best"]["move"]:
            (ROOT/"model/neural-value-disagreement-blend.json").write_text(json.dumps(m,indent=2)+"\n")
            original["value_head"]="model/neural-value-disagreement-blend.json"
            (ROOT/"neural-value-disagreement-blend.json").write_text(json.dumps(original,indent=2)+"\n")
            break
    (ROOT/"accuracy-results/disagreement-blend-regression.json").write_text(json.dumps(checks,indent=2)+"\n")
    print(checks,flush=True)
    if checks[-1]["move"]!=checks[-1]["required"]:
        raise SystemExit("No nonzero update passed the test; keep the incumbent.")


if __name__=="__main__":
    main()
