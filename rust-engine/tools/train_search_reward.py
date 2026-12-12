"""Offline policy search: reward the moves the Rust engine actually plays."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
import random
import tempfile

import chess
import chess.engine
import numpy as np

from teacher_data import key, load

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"accuracy-results"
PARAMETERS=("weights","bias","output")


def json_read(p):
    return json.loads(p.read_text())


def save_json(p,value):
    p.write_text(json.dumps(value,indent=2)+"\n")


def grade_worker(job):
    binary, teacher, configs, rows, depth, nodes = job
    result=[]
    with ExitStack() as s:
        fish=s.enter_context(chess.engine.SimpleEngine.popen_uci(teacher))
        fish.configure({"Threads":1,"Hash":16})
        bots={label:s.enter_context(chess.engine.SimpleEngine.popen_uci([binary,"--config",path]))
              for label,path in configs.items()}
        for r in rows:
            board=chess.Board(r["fen"])
            choices={}
            for label,engine in bots.items():
                move=engine.play(board,chess.engine.Limit(depth=depth),game=object()).move
                choices[label]=move
            best=fish.analyse(board,chess.engine.Limit(nodes=nodes*2),game=object())["pv"][0]
            distinct=sorted(set(choices.values())|{best},key=lambda m:m.uci())
            evaluations={}
            for move in distinct:
                info=fish.analyse(board,chess.engine.Limit(nodes=nodes),
                                  root_moves=[move],game=object())
                cp=info["score"].pov(board.turn).score(mate_score=1500)
                evaluations[move]=cp
            highest=max(evaluations.values())
            result.append({"fen":r["fen"],"game":r["game"],"teacher_move":board.san(best),
                "choices":{label:{"move":board.san(move),"uci":move.uci(),"cp":evaluations[move],
                                  "loss_cp":min(600,highest-evaluations[move])}
                           for label,move in choices.items()}})
    return result


def stats(rows):
    names=rows[0]["choices"]
    result={}
    for name in names:
        regret=np.asarray([r["choices"][name]["loss_cp"] for r in rows],dtype=float)
        # Heavy mistakes get more weight than a few points of agreement.
        objective=regret.mean()+.35*np.maximum(regret-125,0).mean()
        result[name]={"positions":len(regret),"mean_move_loss_cp":round(float(regret.mean()),2),
                      "big_misses_150cp":int(np.sum(regret>=150)),
                      "within_30cp":int(np.sum(regret<=30)),
                      "objective":round(float(objective),4)}
    return result


def paired_bootstrap(rows,old,new):
    groups={}
    for r in rows:
        q=r["choices"]
        groups.setdefault(r["game"],[]).append(q[old]["loss_cp"]-q[new]["loss_cp"])
    sizes=np.array([(sum(x),len(x)) for x in groups.values()])
    draws=np.random.default_rng(4091).integers(0,len(sizes),size=(2500,len(sizes)))
    sums=sizes[draws].sum(axis=1)
    return np.percentile(sums[:,0]/sums[:,1],[2.5,97.5]).round(2).tolist()


def perturb(parent, drift, seed, generation):
    rng=np.random.default_rng(seed)
    params={k:np.asarray(parent[k],dtype=np.float32) for k in PARAMETERS}
    output={"parent":parent}
    # Directions: learned disagreement gradient, a small projection change,
    # or coordinated changes to hidden weights. Both signs compete.
    directions=[
        {k:.10*drift[k] for k in PARAMETERS},
        {"weights":np.zeros_like(params["weights"]),
         "bias":np.zeros_like(params["bias"]),
         "output":rng.normal(0,.012,params["output"].shape)},
        {"weights":rng.normal(0,.004,params["weights"].shape),
         "bias":rng.normal(0,.007,params["bias"].shape),
         "output":rng.normal(0,.004,params["output"].shape)},
    ]
    for i,effect in enumerate(directions):
        for sign in (+1,-1):
            candidate=parent.copy()
            for k in PARAMETERS:
                candidate[k]=(params[k]+sign*effect[k]).round(7).tolist()
            candidate["search_reward_round"]={"generation":generation,"direction":i,"sign":sign}
            output[f"g{generation}d{i}{'p' if sign>0 else 'm'}"]=candidate
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stockfish")
    parser.add_argument("binary",type=Path)
    parser.add_argument("--jobs",type=int,default=6)
    args=parser.parse_args()
    train=load(DATA/"fresh-search-reward-training.json.gz")["rows"]
    test=load(DATA/"fresh-search-reward-test.json.gz")["rows"]
    assert {r["game"] for r in train}.isdisjoint(r["game"] for r in test)
    assert {key(r["fen"]) for r in train}.isdisjoint(key(r["fen"]) for r in test)
    games=sorted({r["game"] for r in train})
    random.Random(86709).shuffle(games)
    dev_games=set(games[:max(9,len(games)//4)])
    batches=[set(games[9::2])-dev_games,set(games[10::2])-dev_games]
    assert batches[0].isdisjoint(batches[1])
    def sample(rows,count,seed,pregame=3):
        rows=list(rows);random.Random(seed).shuffle(rows)
        out=[];counts={}
        for r in rows:
            b=chess.Board(r["fen"])
            if counts.get(r["game"],0)>=pregame or b.legal_moves.count()<7                 or b.is_game_over(claim_draw=True) or abs(r["cp"])>480:
                continue
            out.append(r);counts[r["game"]]=counts.get(r["game"],0)+1
            if len(out)==count:break
        return out

    orig=json_read(ROOT/"model/neural-value-forcing.json")
    driftmod=json_read(ROOT/"model/neural-value-disagreement.json")
    drift={k:np.asarray(driftmod[k])-np.asarray(orig[k]) for k in PARAMETERS}
    cfg=json_read(ROOT/"config.json")
    cfg.pop("opening_book",None);cfg.pop("mate_detector",None)
    cfg["position_model"]=str(ROOT/cfg["position_model"])
    known=next(x for x in json_read(ROOT/"next-results/native-only-loss.json")["critical_moves"] if x["move"]==29)
    known_board=chess.Board(known["fen"])
    assert key(known["fen"]) not in {key(r["fen"]) for r in train+test}
    output={"training":[]}
    with tempfile.TemporaryDirectory() as td:
        temp=Path(td)
        def paths(models):
            configs={}
            for label,model in models.items():
                weights=temp/(label+"-model.json")
                profile=temp/(label+".json")
                save_json(weights,model);save_json(profile,cfg|{"value_head":str(weights)})
                configs[label]=str(profile)
            return configs
        def evaluate(models,rows,depth,n):
            assert len(rows)>=25
            configs=paths(models)
            tasks=[(str(args.binary.resolve()),args.stockfish,configs,rows[i::args.jobs],depth,n)
                   for i in range(args.jobs)]
            with ProcessPoolExecutor(args.jobs) as pool:
                return [r for batch in pool.map(grade_worker,tasks) for r in batch]

        parent=orig
        candidates={"incumbent":orig}
        for i,group in enumerate(batches,1):
            members=perturb(parent,drift,49014+i,i)
            rows=sample([r for r in train if r["game"] in group],45,88107+i,4)
            graded=evaluate(members,rows,4,16000)
            results=stats(graded)
            winner=min(results,key=lambda n:(results[n]["objective"],n!="parent"))
            if winner!="parent":
                parent=members[winner]
                candidates[winner]=parent
            output["training"].append({"generation":i,"winner":winner,"stats":results,
                                       "graded_moves":graded})
            print("Generation",i,"winner",winner,"parent",results["parent"],
                  "selected",results[winner],flush=True)

        configs=paths(candidates)
        guard={}
        for label, config in configs.items():
            with chess.engine.SimpleEngine.popen_uci([str(args.binary.resolve()),"--config",config]) as e:
                mv=e.play(known_board,chess.engine.Limit(depth=6)).move
            guard[label]=known_board.san(mv)
        output["regression"]={"expected":known["deep_best"]["move"],"choices":guard}
        eligible={n:m for n,m in candidates.items()
                  if n=="incumbent" or guard[n]==known["deep_best"]["move"]}
        if len(eligible)<2:
            output["promote"]=False;output["reason"]="No updated checkpoint passed the known-loss regression."
            save_json(DATA/"search-reward-results.json",output)
            print(output["reason"],flush=True);return

        dev=sample([r for r in train if r["game"] in dev_games],52,16708,4)
        dev_rows=evaluate(eligible,dev,5,21000)
        dev_scores=stats(dev_rows)
        winner=min(dev_scores,key=lambda n:(dev_scores[n]["objective"],n!="incumbent"))
        output["validation"]={"selected":winner,"stats":dev_scores,"graded_moves":dev_rows}
        if winner=="incumbent":
            output["promote"]=False;output["reason"]="The incumbent won on development games."
            save_json(DATA/"search-reward-results.json",output)
            print(output["reason"],dev_scores,flush=True);return

        new=eligible[winner]
        # Freeze before any fresh test scoring.
        save_json(ROOT/"model/neural-value-search-reward.json",new)
        play=json_read(ROOT/"config.json")|{"value_head":"model/neural-value-search-reward.json"}
        save_json(ROOT/"neural-value-search-reward.json",play)
        fresh=sample(test,76,481191,3)
        final=evaluate({"incumbent":orig,"candidate":new},fresh,6,40000)
        s=stats(final)
        interval=paired_bootstrap(final,"incumbent","candidate")
        ok=(s["candidate"]["objective"]<s["incumbent"]["objective"]
            and s["candidate"]["big_misses_150cp"]<=s["incumbent"]["big_misses_150cp"]
            and interval[0]>0)
        output.update({"fresh":{"depth":6,"teacher_nodes_per_restricted_move":40000,
                                "stats":s,"improvement_cp_bootstrap95":interval,"graded_moves":final},
                       "promote":ok})
        save_json(DATA/"search-reward-results.json",output)
        print("Fresh fixed-depth result",json.dumps(s),
              "difference interval",interval,"move-quality gate",ok,flush=True)


if __name__=="__main__":
    main()
