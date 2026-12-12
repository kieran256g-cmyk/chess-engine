"""Distill strongest immediate replies; judge checkpoints by actual searched moves."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import tempfile

import chess
import chess.engine
import numpy as np

from teacher_data import key, load, save
from train_value_head import approx_table, matrix
from refine_forcing_value import raw, grad, evaluate
from train_search_reward import grade_worker, stats, paired_bootstrap, save_json

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"accuracy-results"


def collect(job):
    sf,binary,config,roots=job
    sample=[]
    with chess.engine.SimpleEngine.popen_uci(sf) as teacher, chess.engine.SimpleEngine.popen_uci(
             [binary,"--config",config]) as learner:
        teacher.configure({"Threads":1,"Hash":24})
        for r in roots:
            b=chess.Board(r["fen"])
            if b.is_game_over(claim_draw=True) or b.legal_moves.count()<6:
                continue
            own=learner.play(b,chess.engine.Limit(depth=4),game=object()).move
            reference=teacher.analyse(b,chess.engine.Limit(nodes=21000),game=object())
            better=reference.get("pv",[None])[0]
            if better is None:continue
            if better==own:
                alternatives=teacher.analyse(b,chess.engine.Limit(nodes=23000),multipv=3,game=object())
                legal=[v["pv"][0] for v in alternatives if "pv" in v and v["pv"][0]!=better]
                if not legal:continue
                inferior=legal[-1]
                kind="near_alternative"
            else:
                inferior=own
                kind="engine_choice"
            options=[]
            # Start at each candidate's child and let the opponent find a
            # refutation. Never discard it simply because it still gives check.
            for first in (better,inferior):
                child=b.copy();child.push(first)
                if child.is_game_over(claim_draw=True):break
                reply=teacher.analyse(child,chess.engine.Limit(nodes=25000),game=object())
                if not reply.get("pv"):break
                deep=reply["score"].white().score(mate_score=1050)
                nxt=reply["pv"][0]
                child.push(nxt)
                if child.is_game_over(claim_draw=True):break
                options.append({"fen":child.fen(),"cp":int(np.clip(deep,-850,850)),"game":r["game"],
                                "move":first.uci(),"reply":nxt.uci(),
                                "tactical_leaf":child.is_check() or any(child.is_capture(m) or m.promotion for m in child.legal_moves)})
            if len(options)!=2:continue
            sign=1 if b.turn else -1
            gap=sign*(options[0]["cp"]-options[1]["cp"])
            # Comparing two separately searched replies can reverse the cheap
            # initial label. Keep the deeper comparison, not our assumption.
            if abs(gap)<25 or abs(gap)>700:continue
            if gap<0:
                options.reverse()
            sample.append({"root":r["fen"],"game":r["game"],"kind":kind,
                           "good":options[0],"bad":options[1]})
    return sample


def sample(rows,n,seed,game_cap=4):
    seq=list(rows);random.Random(seed).shuffle(seq)
    counts={};result=[]
    for r in seq:
        b=chess.Board(r["fen"])
        if b.is_game_over(claim_draw=True) or b.legal_moves.count()<7 or abs(r["cp"])>585:
            continue
        if counts.get(r["game"],0)>=game_cap: continue
        counts[r["game"]]=counts.get(r["game"],0)+1
        result.append(r)
        if len(result)==n:break
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("sf")
    p.add_argument("engine",type=Path)
    p.add_argument("--jobs",type=int,default=7)
    a=p.parse_args()
    read=lambda name:load(DATA/f"{name}.json.gz")["rows"]
    development=read("fresh-refutation-dev")
    hold=read("fresh-refutation-test")
    sources=[read(n) for n in ("fresh-forcing-training","fresh-disagreement-training",
                               "fresh-quiet-trajectory-training","fresh-search-reward-training")]
    dev_ids={r["game"] for r in development};test_ids={r["game"] for r in hold}
    assert dev_ids.isdisjoint(test_ids)
    forbidden_keys={key(r["fen"]) for r in development+hold}
    roots={}
    for r in (r for pool in sources for r in pool):
        if r["game"] not in dev_ids|test_ids and key(r["fen"]) not in forbidden_keys:
            roots[key(r["fen"])]=r
    roots=sample(roots.values(),690,750212,8)
    assert len(roots)>=400
    base=json.loads((ROOT/"config.json").read_text())
    common=base.copy()
    common.pop("opening_book",None);common.pop("mate_detector",None)
    common["position_model"]=str(ROOT/common["position_model"])
    incumbent=json.loads((ROOT/"model/neural-value-forcing.json").read_text())
    table=approx_table(json.loads((ROOT/"model/teacher-quiet.json").read_text()))
    origin=[np.asarray(incumbent["weights"],dtype=np.float32).T,
            np.asarray(incumbent["bias"],dtype=np.float32),
            np.asarray(incumbent["output"],dtype=np.float32)]
    binary=str(a.engine.resolve())
    with tempfile.TemporaryDirectory() as tmp:
        temp=Path(tmp)
        def write_model(name,model):
            weights=temp/(name+"-weights.json")
            profile=temp/(name+".json")
            save_json(weights,model)
            save_json(profile,common|{"value_head":str(weights)})
            return str(profile)
        configs={"incumbent":write_model("incumbent",incumbent)}
        dataset=DATA/"refutation-training-pairs.json.gz"
        if dataset.exists():
            pairs=load(dataset)["rows"]
        else:
            with ProcessPoolExecutor(a.jobs) as pool:
                pairs=[r for batch in pool.map(collect,[(a.sf,binary,configs["incumbent"],
                                                         roots[j::a.jobs]) for j in range(a.jobs)]) for r in batch]
            pairs=[r for r in pairs if not any(key(r[k]["fen"]) in forbidden_keys for k in ("good","bad"))]
            save(dataset,{"rows":pairs})
        tactical=sum(r[k]["tactical_leaf"] for r in pairs for k in ("good","bad"))
        actual=sum(r["kind"]=="engine_choice" for r in pairs)
        print("Retained",len(pairs),"pairs;",actual,"from engine disagreements;",tactical,"sharp leaves",flush=True)
        assert len(pairs)>=100

        points=matrix(roots,table)
        train=tuple(matrix([r[k] for r in pairs],table) for k in ("good","bad"))
        guard_data=next(r for r in json.loads((ROOT/"next-results/native-only-loss.json").read_text())["critical_moves"] if r["move"]==29)
        guard=chess.Board(guard_data["fen"])
        all_models={"incumbent":incumbent}
        guard_moves={}
        for idx,(lr,anchor,pair_weight,epochs) in enumerate(
                ((.00065,.18,.9,16),(.0011,.14,1.2,16),(.00165,.07,.85,12),
                 (.0010,.11,.70,23),(.0018,.23,1.35,15)),1):
            params=[w.copy() for w in origin]
            m=[np.zeros_like(w) for w in params];v=[w.copy() for w in m]
            rng=np.random.default_rng(290392);step=0
            for epoch in range(1,epochs+1):
                for ix in np.array_split(rng.permutation(len(roots)),13):
                    step+=1
                    x,b,_,y=points
                    choose=rng.integers(0,len(pairs),max(18,len(ix)))
                    good,bad=([r[j][choose] for j in (0,1,3)] for r in train)
                    gap=raw(good[0],params)[-1]-raw(bad[0],params)[-1]+(good[1]-bad[1])/300
                    target=(good[2]-bad[2])/300
                    weight=np.asarray([1.3 if pairs[i]["kind"]=="engine_choice" else .85 for i in choose])
                    # Do not assign opposite gradients when already ranking a
                    # pair correctly by the target margin. Concentrate on misses.
                    sign=np.sign(target)
                    needed=np.minimum(abs(target),1.3)-sign*gap
                    dp=-sign*np.clip(needed,0.,.9)*weight*pair_weight/len(choose)
                    gg=grad(good[0],params,dp)
                    gb=grad(bad[0],params,-dp)
                    diff=raw(x[ix],params)[-1]-(y[ix]-b[ix])/300
                    stress=np.where(abs(y[ix])<=150,1.15,1.)
                    gp=grad(x[ix],params,np.clip(diff,-.55,.55)*stress/len(ix)*.65)
                    for j in range(3):
                        g=gg[j]+gb[j]+gp[j]+anchor*(params[j]-origin[j])
                        m[j]=.9*m[j]+.1*g;v[j]=.999*v[j]+.001*g*g
                        params[j]-=lr*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)

            changed=incumbent|{"weights":params[0].T.round(7).tolist(),"bias":params[1].round(7).tolist(),
                "output":params[2].round(7).tolist(),
                "refutation_round":{"lr":lr,"anchor":anchor,"pair_weight":pair_weight,"epochs":epochs}}
            for frac in (1.,.35):
                name=f"r{idx}_{int(frac*100)}"
                model=changed.copy()
                for k in ("weights","bias","output"):
                    old=np.asarray(incumbent[k])
                    model[k]=(old+frac*(np.asarray(changed[k])-old)).round(7).tolist()
                model["refutation_blend"]=frac
                config=write_model(name,model)
                with chess.engine.SimpleEngine.popen_uci([binary,"--config",config]) as bot:
                    reply=bot.play(guard,chess.engine.Limit(depth=6)).move
                guard_moves[name]=guard.san(reply)
                if guard_moves[name]=="Bd4":
                    all_models[name]=model
                    configs[name]=config
                    break

        report=dict(training_pairs=len(pairs),sharp_leaves=tactical,engine_disagreements=actual,
                    guard_moves=guard_moves,model=None,promotion=False)
        if len(configs)==1:
            save_json(DATA/"refutation-round-results.json",report)
            print("All experimental weights failed the existing tactical regression.",flush=True);return

        def compare(profiles,rs,depth,nodes):
            with ProcessPoolExecutor(a.jobs) as pool:
                return [r for batch in pool.map(grade_worker,[(binary,a.sf,profiles,rs[j::a.jobs],depth,nodes)
                                                             for j in range(a.jobs)]) for r in batch]
        dev=compare(configs,sample(development,76,39198),5,30000)
        score=stats(dev)
        winner=min(score,key=lambda n:(score[n]["objective"],n!="incumbent"))
        report.update({"model":winner,"development":score})
        print("Development",score,"selected",winner,flush=True)
        if winner=="incumbent":
            save_json(DATA/"refutation-round-results.json",report)
            return
        m=all_models[winner]
        save_json(ROOT/"model/neural-value-refutations.json",m)
        save_json(ROOT/"neural-value-refutations.json",base|{"value_head":"model/neural-value-refutations.json"})
        final=compare({n:configs[n] for n in ("incumbent",winner)},sample(hold,112,31604),6,46000)
        marks=stats(final)
        interval=paired_bootstrap(final,"incumbent",winner)
        ok=(interval[0]>0 and marks[winner]["objective"]<marks["incumbent"]["objective"]
            and marks[winner]["big_misses_150cp"]<=marks["incumbent"]["big_misses_150cp"])
        report.update({"fresh":marks,"improvement_interval_cp95":interval,"promotion":ok,"moves":final})
        save_json(DATA/"refutation-round-results.json",report)
        print("Fresh",marks,"paired CI",interval,"move gate",ok,flush=True)


if __name__=="__main__":
    main()
