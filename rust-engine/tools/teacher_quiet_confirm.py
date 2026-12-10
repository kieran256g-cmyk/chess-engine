"""Confirm the quiet evaluator on a second, independently seeded fresh arena."""
import argparse
import gzip
import json
from pathlib import Path
from teacher_arena import run,starts
from teacher_data import key

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary",type=Path);p.add_argument("data",type=Path)
    p.add_argument("--jobs",type=int,default=8)
    a=p.parse_args()
    d=a.data.resolve()
    with gzip.open(d/"quiet-training-leaves.json.gz","rt") as f:
        forbidden={key(r["fen"]) for r in json.load(f)}
    source="confirmation-games.json.gz"
    roster=[r for r in starts(d,22,910524,set(),source) if key(r["fen"]) not in forbidden][:16]
    if len(roster)<14:raise ValueError("not enough disjoint confirmation pairs")
    run(str(a.binary.resolve()),d,("teacher-quiet","original"),"quiet-confirmation",roster,a.jobs,55,185)
if __name__=="__main__":main()
