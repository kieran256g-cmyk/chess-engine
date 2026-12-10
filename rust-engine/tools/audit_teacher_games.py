"""Check that test-game positions after each supplied opening are not training FENs."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import chess.pgn

from teacher_data import load,key

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    a=p.parse_args()
    baseline={key(row["fen"]) for n in ("training","validation") for row in load(a.folder/f"{n}-labelled.json.gz")["rows"]}
    with gzip.open(a.folder/"tactics-training-pairs.json.gz","rt") as f:
        augmented=baseline|{key(s[k]) for s in json.load(f) for k in ("root","good","bad")}
    quiet_path=a.folder/"quiet-training-leaves.json.gz"
    if quiet_path.exists():
        with gzip.open(quiet_path,"rt") as f: quiet={key(r["fen"]) for r in json.load(f)}
    else: quiet=set()
    audits={}
    for file in sorted(a.folder.glob("*.pgn")):
        raw=json.loads(file.with_suffix(".json").read_text())
        names=[raw["summary"]["challenger"],raw["summary"]["incumbent"]]
        blocked=baseline if all(n in ("teacher-structure","teacher-attack","original") for n in names) else augmented
        if "teacher-quiet" in names: blocked=blocked|quiet
        total=0;counts=Counter();hit_count=0;excluded_pairs=set();records=[]
        roster={i:s for i,s in enumerate(raw["starts"],1)}
        with file.open() as pgn:
            for row in raw["games"]:
                g=chess.pgn.read_game(pgn)
                assert g is not None and not g.errors
                b=g.board();cut=len(roster[row["pair"]]["line"])
                checked=[]
                for i,m in enumerate(g.mainline_moves(),1):
                    b.push(m)
                    if i>=cut:checked.append(key(b.fen()))
                overlaps=sum(k in blocked for k in checked)
                total+=1
                records.append((row["pair"],row["result"]))
                if overlaps:
                    excluded_pairs.add(row["pair"])
                    hit_count+=overlaps
            assert chess.pgn.read_game(pgn) is None
        for pair,result in records:
            if pair not in excluded_pairs:
                counts[result]+=1
        audits[file.stem]={"games":total,"excluded_pairs_for_overlap":len(excluded_pairs),
                          "excluded_games":sum(pair in excluded_pairs for pair,_ in records),"overlap_positions":hit_count,
                          **{name:counts[name] for name in ("win","draw","loss","unfinished")}}
        print(file.stem,audits[file.stem])
    (a.folder/"arena-position-audit.json").write_text(json.dumps(audits,indent=2)+"\n")
if __name__=="__main__":main()
