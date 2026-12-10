"""Compare cache on/off at equal search depth, plus a strict-search score check."""
import argparse,gzip,json,random,re,statistics,time
from pathlib import Path
import chess,chess.engine
ROOT=Path(__file__).resolve().parents[1]

def configs(base,out,strict,compact):
    v=json.loads(base.read_text())
    v.pop("opening_book",None)
    for k in ["position_model","move_model","tactical_model","threat_eval","activity_eval"]:
        if v.get(k):v[k]=str((base.parent/v[k]).resolve())
    if strict:v["late_move_reduction"]=False
    mode="strict" if strict else "normal"
    files=[]
    for setting in (False,True):
        v["score_cache"]=setting
        v["compact_score_cache"]=compact and setting
        p=out/f"internal-{mode}-{setting}.json"
        p.write_text(json.dumps(v))
        files.append(p)
    return files

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary",type=Path);p.add_argument("out",type=Path);p.add_argument("--compact",action="store_true")
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    with gzip.open(ROOT/"teacher-results/fresh-test-labelled.json.gz","rt") as f:
        rows=json.load(f)["rows"]
    rng=random.Random(911116);rng.shuffle(rows)
    chosen=[]
    for row in rows:
        pos=chess.Board(row["fen"])
        if not pos.outcome(claim_draw=True) and pos.legal_moves.count()>=9:
            chosen.append(pos)
        if len(chosen)==32:break
    data=[]
    for strict in (True,False):
        ff=configs(ROOT/"cache-control.json",a.out,strict,a.compact)
        depth=5 if strict else 6
        boards=chosen[:16] if strict else chosen
        with chess.engine.SimpleEngine.popen_uci([str(a.binary.resolve()),"--config",str(ff[0])]) as off,              chess.engine.SimpleEngine.popen_uci([str(a.binary.resolve()),"--config",str(ff[1])]) as on:
            for i,b in enumerate(boards):
                row={"fen":b.fen(),"strict":strict}
                for label,e in ([("off",off),("on",on)] if i%2==0 else [("on",on),("off",off)]):
                    t=time.perf_counter()
                    r=e.play(b,chess.engine.Limit(depth=depth),game=object(),info=chess.engine.INFO_ALL)
                    wall=(time.perf_counter()-t)*1000
                    assert r.move in b.legal_moves
                    stats=re.search(r"score-cache hits (\d+) stores (\d+)",r.info.get("string",""))
                    row[label]={"move":r.move.uci(),"nodes":r.info["nodes"],"score":str(r.info["score"].relative),
                                "ms":round(wall,2),"hits":int(stats[1]) if stats else 0,
                                "stores":int(stats[2]) if stats else 0}
                if strict: assert row["off"]["score"]==row["on"]["score"],row
                data.append(row)
    main=[r for r in data if not r["strict"]]
    summary={"strict_equal_score_count":sum(r["strict"] for r in data),
             "test_positions":len(main),"mean_nodes_without":round(statistics.mean(r["off"]["nodes"] for r in main)),
             "mean_nodes_with":round(statistics.mean(r["on"]["nodes"] for r in main)),
             "median_node_ratio":round(statistics.median(r["on"]["nodes"]/r["off"]["nodes"] for r in main),4),
             "median_wall_ratio":round(statistics.median(r["on"]["ms"]/r["off"]["ms"] for r in main),4),
             "cached_cutoffs":sum(r["on"]["hits"] for r in main),"stored_scores":sum(r["on"]["stores"] for r in main)}
    (a.out/"fixed-depth.json").write_text(json.dumps({"summary":summary,"positions":data},indent=2)+"\n")
    print(summary,flush=True)
if __name__=="__main__":main()
