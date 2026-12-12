"""Train the static evaluator on quiet boards reached after stronger replies."""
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
from refine_forcing_value import grad, raw, evaluate
from train_search_reward import grade_worker, stats, paired_bootstrap, save_json

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"accuracy-results"


def quiet(board):
    if board.is_check():
        return False
    for move in board.legal_moves:
        if move.promotion:
            return False
        # An ordinary capture can be present without making this a forcing
        # leaf. Avoid hanging pieces here; defended exchanges are allowed.
        if board.is_capture(move) and not board.attackers(not board.turn,move.to_square):
            return False
    return True


def trajectories(job):
    sf, binary, config, rows = job
    pairs=[]
    with chess.engine.SimpleEngine.popen_uci(sf) as fish, chess.engine.SimpleEngine.popen_uci(
        [binary,"--config",config]) as student:
        fish.configure({"Threads":1,"Hash":24})
        for row in rows:
            b=chess.Board(row["fen"])
            if b.is_game_over(claim_draw=True) or b.is_check() or b.legal_moves.count()<8:
                continue
            attempt=student.play(b,chess.engine.Limit(depth=4),game=object()).move
            main=fish.analyse(b,chess.engine.Limit(nodes=32000),game=object())
            master=main.get("pv",[None])[0]
            if master is None:continue
            if attempt==master:
                tops=fish.analyse(b,chess.engine.Limit(nodes=33000),multipv=3,game=object())
                others=[v["pv"][0] for v in tops if "pv" in v and v["pv"][0]!=master]
                if not others:continue
                attempt=others[-1]
                source="plausible"
            else:
                source="decision_error"
            branches=[fish.analyse(b,chess.engine.Limit(nodes=41000),
                                   root_moves=[m],game=object()) for m in (master,attempt)]
            root_cp=[v["score"].pov(b.turn).score(mate_score=1300) for v in branches]
            if not (35<=root_cp[0]-root_cp[1]<=600 and max(map(abs,root_cp))<=780):
                continue
            leaves=[]
            # Advance each continuation independently until immediate capture
            # choices have settled. Re-evaluate the new board, don't inherit
            # the root value and pretend it is an exact value after the moves.
            for branch in branches:
                moves=branch.get("pv",[])
                child=b.copy()
                eligible=[]
                for ply,m in enumerate(moves[:8],1):
                    child.push(m)
                    if ply>=4 and not child.is_check() and not child.is_game_over(claim_draw=True):
                        eligible.append((child.copy(stack=True),ply))
                        if quiet(child):
                            break
                if not eligible:break
                child,ply=eligible[-1]
                label=fish.analyse(child,chess.engine.Limit(nodes=55000),game=object())
                cp=label["score"].white().score(mate_score=1300)
                if abs(cp)>850:break
                leaves.append({"fen":child.fen(),"cp":cp,"game":row["game"],
                               "line":[m.uci() for m in moves[:ply]],"plies":ply})
            if len(leaves)!=2:continue
            direction=1 if b.turn else -1
            if not 25<=direction*(leaves[0]["cp"]-leaves[1]["cp"])<=660:
                continue
            pairs.append({"game":row["game"],"root":row["fen"],"type":source,"root_child_scores":root_cp,
                          "good":leaves[0],"bad":leaves[1]})
    return pairs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("sf")
    p.add_argument("engine",type=Path)
    p.add_argument("--jobs",type=int,default=6)
    a=p.parse_args()
    trainer=load(DATA/"fresh-quiet-trajectory-training.json.gz")["rows"]
    hold=load(DATA/"fresh-quiet-trajectory-test.json.gz")["rows"]
    assert {r["game"] for r in trainer}.isdisjoint(r["game"] for r in hold)
    assert {key(r["fen"]) for r in trainer}.isdisjoint(key(r["fen"]) for r in hold)
    binary=str(a.engine.resolve())
    original=json.loads((ROOT/"config.json").read_text())
    common=original.copy()
    common.pop("opening_book",None);common.pop("mate_detector",None)
    common["position_model"]=str(ROOT/common["position_model"])
    parent=json.loads((ROOT/"model/neural-value-forcing.json").read_text())
    prior=[np.asarray(parent["weights"],dtype=np.float32).T,
           np.asarray(parent["bias"],dtype=np.float32),
           np.asarray(parent["output"],dtype=np.float32)]
    table=approx_table(json.loads((ROOT/"model/teacher-quiet.json").read_text()))
    test_keys={key(r["fen"]) for r in hold}
    dev_games=sorted({r["game"] for r in trainer});random.Random(750941).shuffle(dev_games)
    dev_games=set(dev_games[:max(12,len(dev_games)//3)])
    report={}
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        def profile(name,model):
            weights=tmp/(name+"-weights.json");config=tmp/(name+".json")
            save_json(weights,model);save_json(config,common|{"value_head":str(weights)})
            return str(config)
        base=profile("incumbent",parent)
        path=DATA/"quiet-trajectory-pairs-stable.json.gz"
        if path.exists():
            pairs=load(path)["rows"]
        else:
            sample=list(trainer);random.Random(1409).shuffle(sample)
            with ProcessPoolExecutor(a.jobs) as pool:
                pairs=[r for block in pool.map(trajectories,
                           [(a.sf,binary,base,sample[i::a.jobs]) for i in range(a.jobs)]) for r in block]
            pairs=[r for r in pairs if all(key(r[k]["fen"]) not in test_keys for k in ("good","bad"))]
            save(path,{"rows":pairs})
        # Add longer continuations from the previous round's training pool,
        # not its test games. Development retains its original game split.
        extra_path=DATA/"quiet-trajectory-replay-pairs.json.gz"
        if extra_path.exists():
            extra=load(extra_path)["rows"]
        else:
            roots=load(DATA/"fresh-disagreement-training.json.gz")["rows"]
            roots=[r for r in roots if r["game"] not in dev_games and key(r["fen"]) not in test_keys]
            with ProcessPoolExecutor(a.jobs) as pool:
                extra=[r for block in pool.map(trajectories,
                        [(a.sf,binary,base,roots[i::a.jobs]) for i in range(a.jobs)]) for r in block]
            extra=[r for r in extra if all(key(r[k]["fen"]) not in test_keys for k in ("good","bad"))]
            save(extra_path,{"rows":extra})
        pairs.extend(extra)
        new=[r for r in pairs if r["game"] not in dev_games]
        validation=[r for r in pairs if r["game"] in dev_games]
        print("Quiet-leaf train/dev pairs",len(new),len(validation),flush=True)
        assert len(new)>=16 and len(validation)>=8,(len(new),len(validation))
        pair=lambda records:tuple(matrix([r[k] for r in records],table) for k in ("good","bad"))
        training=pair(new);devpair=pair(validation)
        dev_rows=[r for r in trainer if r["game"] in dev_games]
        # Keep some pointwise experience so a narrow tactical fine-tune
        # does not forget ordinary positions or close endgames.
        replay=[r for r in trainer if r["game"] not in dev_games]
        old=load(DATA/"fresh-forcing-training.json.gz")["rows"]
        old=[r for r in old if key(r["fen"]) not in test_keys]
        replay+=old
        p0=matrix(replay,table)
        p1=matrix([r[k] for r in new for k in ("good","bad")],table)
        dev=matrix(dev_rows,table)
        baseline=evaluate(dev,devpair,prior)
        variants=[]
        for lr,ridge,trajectory_weight in ((.0012,.10,.65),(.0018,.10,1.),(.0024,.12,1.4),(.0017,.04,1.6)):
            p=[v.copy() for v in prior];m=[np.zeros_like(v) for v in p];v=[z.copy() for z in m]
            rng=np.random.default_rng(48624);step=0
            for epoch in range(1,25):
                for ids in np.array_split(rng.permutation(len(p0[0])),10):
                    step+=1
                    k=rng.integers(0,len(p1[0]),max(12,len(ids)//2))
                    moves=rng.integers(0,len(new),max(10,len(ids)//2))
                    z,b,_,y=p0
                    gs=grad(z[ids],p,np.clip(raw(z[ids],p)[-1]-(y[ids]-b[ids])/300,-.55,.55)/len(ids))
                    z,b,_,y=p1
                    gl=grad(z[k],p,np.clip(raw(z[k],p)[-1]-(y[k]-b[k])/300,-.6,.6)*trajectory_weight/len(k))
                    good,bad=([data[i][moves] for i in (0,1,3)] for data in training)
                    loss=np.clip(raw(good[0],p)[-1]-raw(bad[0],p)[-1]
                         +(good[1]-bad[1]-good[2]+bad[2])/300,-.65,.65)*.35/len(moves)
                    g1=grad(good[0],p,loss);g2=grad(bad[0],p,-loss)
                    for j in range(3):
                        g=gs[j]+gl[j]+g1[j]+g2[j]+ridge*(p[j]-prior[j])
                        m[j]=.9*m[j]+.1*g;v[j]=.999*v[j]+.001*g*g
                        p[j]-=lr*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
                if epoch in (8,16,24):
                    s=evaluate(dev,devpair,p)
                    objective=.45*s["mae"]+.35*s["near_mae"]+.20*s["pair_gap_mae"]-20*s["pair_accuracy"]
                    variants.append((objective,[q.copy() for q in p],dict(lr=lr,ridge=ridge,
                                      trajectory_weight=trajectory_weight,epoch=epoch),s))
        variants.sort(key=lambda x:x[0])
        chosen_models={"incumbent":parent}
        chosen_profiles={"incumbent":base}
        guard_board=chess.Board(next(r["fen"] for r in json.loads((ROOT/"next-results/native-only-loss.json").read_text())["critical_moves"] if r["move"]==29))
        for ix, (_,params,meta,_) in enumerate(variants[:6],1):
            model=parent|{"weights":params[0].T.round(7).tolist(),"bias":params[1].round(7).tolist(),
                          "output":params[2].round(7).tolist(),"quiet_trajectory_recipe":meta}
            label=f"trajectory{ix}"
            c=profile(label,model)
            with chess.engine.SimpleEngine.popen_uci([binary,"--config",c]) as e:
                move=e.play(guard_board,chess.engine.Limit(depth=6)).move
            if guard_board.san(move)=="Bd4":
                chosen_models[label]=model
                chosen_profiles[label]=c
                if len(chosen_models)>=4:break
        report.update({"training_pairs":len(new),"formation_dev_pairs":len(validation),
                       "median_plies_to_quiet":float(np.median([r[k]["plies"] for r in new for k in ("good","bad")])),
                       "training_student_misses":sum(r["type"]=="decision_error" for r in new),
                       "baseline_development":baseline,"passed_tactical_guard":list(chosen_models)})
        def choose_rows(rs,count,seed):
            rs=list(rs);random.Random(seed).shuffle(rs)
            return [r for r in rs if not chess.Board(r["fen"]).is_game_over(claim_draw=True)
                    and chess.Board(r["fen"]).legal_moves.count()>=8 and abs(r["cp"])<500][:count]
        def grade(profiles,rs,depth,nodes):
            with ProcessPoolExecutor(a.jobs) as pool:
                return [r for batch in pool.map(grade_worker,[(binary,a.sf,profiles,rs[j::a.jobs],depth,nodes)
                                                             for j in range(a.jobs)]) for r in batch]
        if len(chosen_models)==1:
            print("No trained candidate kept the known defense; retaining incumbent.",flush=True)
            report.update({"selected":"incumbent","promote":False})
            save_json(DATA/"quiet-trajectory-results.json",report);return
        # Development positions for move ranking remain game-disjoint from
        # training; the independent final test is not part of this selection.
        graded=grade(chosen_profiles,choose_rows(dev_rows,64,521213),5,24000)
        std=stats(graded)
        winner=min(std,key=lambda label:(std[label]["objective"],label!="incumbent"))
        report.update({"selected":winner,"dev_move_scores":std})
        print("Development move quality",std,"selected",winner,flush=True)
        if winner=="incumbent":
            report["promote"]=False
            save_json(DATA/"quiet-trajectory-results.json",report);return
        save_json(ROOT/"model/neural-value-quiet-trajectory.json",chosen_models[winner])
        save_json(ROOT/"neural-value-quiet-trajectory.json",original|{"value_head":"model/neural-value-quiet-trajectory.json"})
        test=grade({k:chosen_profiles[k] for k in ("incumbent",winner)},choose_rows(hold,105,901422),6,49000)
        interval=paired_bootstrap(test,"incumbent",winner)
        comparison=stats(test)
        passed=(interval[0]>0 and comparison[winner]["objective"]<comparison["incumbent"]["objective"]
                and comparison[winner]["big_misses_150cp"]<=comparison["incumbent"]["big_misses_150cp"])
        report.update({"promote":passed,"fresh_stats":comparison,"bootstrap_95":interval,"fresh_moves":test})
        save_json(DATA/"quiet-trajectory-results.json",report)
        print("Fresh test",comparison,"interval",interval,"passed",passed,flush=True)


if __name__=="__main__":
    main()
