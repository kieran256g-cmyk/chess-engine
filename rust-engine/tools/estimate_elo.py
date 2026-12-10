"""Report an Elo-equivalent score on this opponent ladder (not a human rating)."""
import json
from pathlib import Path
import math
import statistics
import sys


def fit(rows, unfinished=None):
    w = {"win": 1.0, "draw": .5, "loss": 0., "unfinished": unfinished}
    data = [(int(g["level"]), w[g["result"]]) for g in rows if w[g["result"]] is not None]
    actual = sum(p for _, p in data)
    if not data or not 0 < actual < len(data):
        return None, None
    def expected(rating, opponent):
        return 1/(1+10**((opponent-rating)/400))
    lo, hi = -400, 4000
    for _ in range(65):
        mid=(lo+hi)/2
        if sum(expected(mid,r) for r,_ in data) > actual:
            hi=mid
        else:
            lo=mid
    est=(lo+hi)/2
    # Approximate nominal error only; opening pairs and rating noise aren't iid.
    k=math.log(10)/400
    info=k*k*sum((p:=expected(est,r))*(1-p) for r,_ in data)
    return round(est), round(1.96/math.sqrt(info))


if __name__ == "__main__":
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path("benchmark")
    rows=[]
    for f in sorted(root.glob("elo-*.json")):
        g=json.loads(f.read_text())["games"]
        rows.extend(g)
        print(f.stem, {x:sum(y["result"]==x for y in g) for x in ("win","draw","loss","unfinished")},
              "avg Rust ms", round(statistics.mean(x["mean_ms"] for x in g),1))
    est, margin=fit(rows)
    print("Completed games estimate (+/- nominal 95% margin):",est,margin)
    print("If every unfinished were a loss / draw / win:",
          [fit(rows,x)[0] for x in (0,.5,1)])
