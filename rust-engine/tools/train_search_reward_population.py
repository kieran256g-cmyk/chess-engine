"""Broader, fixed-depth selection on actual move choices, no static loss fitting."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import tempfile

import chess
import chess.engine
import numpy as np

from teacher_data import key, load
from train_search_reward import grade_worker, stats, paired_bootstrap, PARAMETERS, save_json

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"accuracy-results"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stockfish")
    p.add_argument("binary",type=Path)
    p.add_argument("--jobs",type=int,default=7)
    a=p.parse_args()
    tune=load(DATA/"fresh-search-reward-training.json.gz")["rows"]
    hold=load(DATA/"fresh-search-reward-test.json.gz")["rows"]
    assert {key(r["fen"]) for r in tune}.isdisjoint(key(r["fen"]) for r in hold)
    assert {r["game"] for r in tune}.isdisjoint(r["game"] for r in hold)
    def load_model(name):
        return json.loads((ROOT/f"model/neural-value-{name}.json").read_text())
    old=load_model("forcing")
    other=load_model("disagreement")
    sound=load_model("sound")
    candidates={"incumbent":old}
    for label,reference,scale in (
            ("drift_p20",other,.20),("drift_m15",other,-.15),
            ("drift_m35",other,-.35),("sound_p20",sound,.20),
            ("sound_p45",sound,.45),
            ("sound_m20",sound,-.20)):
        m=old.copy()
        for k in PARAMETERS:
            o=np.asarray(old[k]); c=np.asarray(reference[k])
            m[k]=(o+scale*(c-o)).round(7).tolist()
        m["search_reward_population"]={"direction":label,"step":scale}
        candidates[label]=m
    for scale in (.91,1.08):
        m=old.copy()
        m["output"]=(np.asarray(m["output"])*scale).round(7).tolist()
        m["search_reward_population"]={"direction":"projection","scale":scale}
        candidates[f"projection_{scale}"]=m

    cfg=json.loads((ROOT/"config.json").read_text())
    cfg.pop("opening_book",None); cfg.pop("mate_detector",None)
    cfg["position_model"]=str(ROOT/cfg["position_model"])
    loss=next(x for x in json.loads((ROOT/"next-results/native-only-loss.json").read_text())["critical_moves"] if x["move"]==29)
    guard=chess.Board(loss["fen"])
    def sample(rows,count,seed,game_cap):
        rows=list(rows);random.Random(seed).shuffle(rows)
        seen={}; output=[]
        for r in rows:
            b=chess.Board(r["fen"])
            if seen.get(r["game"],0)>=game_cap or b.is_game_over(claim_draw=True)                 or b.legal_moves.count()<7 or abs(r["cp"])>520:
                continue
            seen[r["game"]]=seen.get(r["game"],0)+1
            output.append(r)
            if len(output)==count:break
        return output
    meta={}
    with tempfile.TemporaryDirectory() as tmp:
        temp=Path(tmp)
        paths={}
        for label,m in candidates.items():
            model=temp/(label+".model.json");profile=temp/(label+".json")
            save_json(model,m);save_json(profile,cfg|{"value_head":str(model)})
            paths[label]=str(profile)
        binary=str(a.binary.resolve())
        def evaluate(names,positions,depth,nodes):
            work=(binary,a.stockfish,{k:paths[k] for k in names})
            with ProcessPoolExecutor(a.jobs) as pool:
                return [r for batch in pool.map(grade_worker,[(*work,positions[i::a.jobs],depth,nodes)
                                                               for i in range(a.jobs)]) for r in batch]
        acceptable=["incumbent"]; guard_moves={}
        for n,profile in paths.items():
            with chess.engine.SimpleEngine.popen_uci([binary,"--config",profile]) as e:
                mv=e.play(guard,chess.engine.Limit(depth=6)).move
            guard_moves[n]=guard.san(mv)
            if n!="incumbent" and guard_moves[n]==loss["deep_best"]["move"]:
                acceptable.append(n)
        meta["guard"]=guard_moves
        print("Regression check:",guard_moves,flush=True)
        if len(acceptable)==1:
            meta["selected"]="incumbent";meta["promote"]=False
            save_json(DATA/"search-reward-population.json",meta)
            return

        # The previous whole round did not open the independent final pack.
        # Use two game-disjoint tuning groups here; the test is still unseen.
        games=sorted({r["game"] for r in tune})
        random.Random(6173429).shuffle(games)
        dev_games=set(games[:len(games)//2])
        rows=sample([r for r in tune if r["game"] not in dev_games],68,126420,4)
        stage=evaluate(acceptable,rows,5,23000)
        scores=stats(stage)
        meta["training"]={"stats":scores,"graded_moves":stage}
        shortlist=["incumbent"]+sorted((n for n in acceptable if n!="incumbent"),
                                        key=lambda n:scores[n]["objective"])[:3]
        print("Depth 5 selection:",scores,flush=True)
        validation=sample([r for r in tune if r["game"] in dev_games],72,934702,4)
        stage=evaluate(shortlist,validation,6,29000)
        scores=stats(stage)
        winner=min(scores,key=lambda n:(scores[n]["objective"], n!="incumbent"))
        meta["validation"]={"selected":winner,"stats":scores,"graded_moves":stage}
        print("Depth 6 validation:",scores,"selected",winner,flush=True)
        if winner=="incumbent":
            meta["selected"]=winner;meta["promote"]=False
            save_json(DATA/"search-reward-population.json",meta)
            return
        m=candidates[winner]
        save_json(ROOT/"model/neural-value-search-reward.json",m)
        profile=json.loads((ROOT/"config.json").read_text()) | {"value_head":"model/neural-value-search-reward.json"}
        save_json(ROOT/"neural-value-search-reward.json",profile)

        fresh=sample(hold,87,169181,4)
        final=evaluate(["incumbent",winner],fresh,6,50000)
        scores=stats(final)
        bounds=paired_bootstrap(final,"incumbent",winner)
        incumbent=scores["incumbent"];candidate=scores[winner]
        passed=(candidate["objective"]<incumbent["objective"]
                and candidate["big_misses_150cp"]<=incumbent["big_misses_150cp"]
                and bounds[0]>0)
        meta.update({"selected":winner,"fresh":{"stats":scores,"graded_moves":final,
                    "bootstrap_95":bounds},"promote":passed})
        save_json(DATA/"search-reward-population.json",meta)
        print("Fresh decision:",scores,"CI",bounds,"passed",passed,flush=True)


if __name__=="__main__":
    main()
