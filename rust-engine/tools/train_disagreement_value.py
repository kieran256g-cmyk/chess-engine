"""Learn from actual search disagreements with a stronger offline teacher."""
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
from refine_forcing_value import evaluate, grad, raw

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"accuracy-results"
BASELINE=ROOT/"model/neural-value-forcing.json"


def collect(job):
    fish, engine, config, rows, high_quality = job
    out=[]
    with chess.engine.SimpleEngine.popen_uci(fish) as sf, chess.engine.SimpleEngine.popen_uci(
        [engine,"--config",config]) as bot:
        sf.configure({"Threads":1,"Hash":24})
        for r in rows:
            b=chess.Board(r["fen"])
            if b.is_game_over(claim_draw=True) or b.is_check() or b.legal_moves.count()<7:
                continue
            master=sf.analyse(b,chess.engine.Limit(nodes=42000 if high_quality else 21000),game=object())
            if not master.get("pv"):
                continue
            chosen=bot.play(b,chess.engine.Limit(depth=4),game=object()).move
            proposed=master["pv"][0]
            if chosen==proposed:
                # Even when they agree, an alternative close enough to be
                # tempting teaches how much the continuation is worth.
                choices=sf.analyse(b,chess.engine.Limit(nodes=30000),multipv=3,game=object())
                choices=[a for a in choices if a.get("pv") and a["pv"][0]!=proposed]
                if not choices:continue
                skipped=choices[-1]["pv"][0]
                kind="plausible_alternative"
            else:
                skipped=chosen
                kind="actual_engine_disagreement"
            grades=[sf.analyse(b,chess.engine.Limit(nodes=45000 if high_quality else 23000),
                               root_moves=[m],game=object()) for m in (proposed,skipped)]
            s=[a["score"].pov(b.turn).score(mate_score=1300) for a in grades]
            if not 40<=s[0]-s[1]<=500 or s[0]<-600 or abs(s[1])>760:
                continue
            line=[]
            for info in grades:
                moves=info.get("pv",[])
                if len(moves)<2:break
                after=b.copy()
                for m in moves[:2]:after.push(m)
                if after.is_check() or after.is_game_over(claim_draw=True):break
                score=info["score"].white().score(mate_score=1100)
                line.append(dict(fen=after.fen(),cp=score,game=r["game"]))
            if len(line)==2 and key(line[0]["fen"])!=key(line[1]["fen"]):
                out.append({"game":r["game"],"root":r["fen"],"kind":kind,
                            "preferred":proposed.uci(),"alternative":skipped.uci(),
                            "good":line[0],"bad":line[1]})
    return out


def make_pairs(a,name,rows,high_quality,max_rows,config):
    path=DATA/f"disagreement-pairs-{name}.json.gz"
    if path.exists():return load(path)["rows"]
    pool=list(rows)
    random.Random(91408 if high_quality else 44187).shuffle(pool)
    pool=pool[:max_rows]
    spec=(a.stockfish,str(a.binary.resolve()),str(config))
    with ProcessPoolExecutor(a.jobs) as workers:
        pairs=[r for batch in workers.map(collect,[(*spec,pool[i::a.jobs],high_quality)
                                                   for i in range(a.jobs)]) for r in batch]
    save(path,{"rows":pairs})
    return pairs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stockfish")
    p.add_argument("binary",type=Path)
    p.add_argument("--jobs",type=int,default=6)
    a=p.parse_args()
    training=load(DATA/"fresh-disagreement-training.json.gz")["rows"]
    hold=load(DATA/"fresh-disagreement-test.json.gz")["rows"]
    assert {x["game"] for x in training}.isdisjoint(x["game"] for x in hold)
    profile=json.loads((ROOT/"neural-value-forcing.json").read_text())
    profile.pop("opening_book",None)
    profile["position_model"]=str(ROOT/profile["position_model"])
    profile["value_head"]=str(ROOT/profile["value_head"])
    with tempfile.TemporaryDirectory() as temp:
        config=Path(temp)/"active-training.json"
        config.write_text(json.dumps(profile))
        raw_pairs=make_pairs(a,"training",training,False,350,config)
        print("Training pairs before split:",len(raw_pairs),flush=True)
        old_pairs=load(DATA/"forcing-pairs-training.json.gz")["rows"]
        games=sorted({r["game"] for r in training})
        random.Random(921923).shuffle(games)
        dev_games=set(games[:max(9,len(games)//3)])
        test_keys={key(r["fen"]) for r in hold}
        train_games={r["game"] for r in training}-dev_games
        clean=lambda r: all(key(r[k]["fen"]) not in test_keys for k in ("good","bad"))
        tr_pairs=[r for r in raw_pairs if r["game"] in train_games and clean(r)]
        dv_pairs=[r for r in raw_pairs if r["game"] in dev_games and clean(r)]
        assert len(tr_pairs)>=15 and len(dv_pairs)>=8,(len(tr_pairs),len(dv_pairs))
        table=approx_table(json.loads((ROOT/"model/teacher-quiet.json").read_text()))
        pair=lambda rows:tuple(matrix([r[k] for r in rows],table) for k in ("good","bad"))
        point=list(r for r in training if r["game"] in train_games)
        prior_train=load(DATA/"fresh-forcing-training.json.gz")["rows"]
        point.extend(r for r in prior_train if key(r["fen"]) not in test_keys)
        sound=load(DATA/"fresh-sound-training.json.gz")["rows"]
        random.Random(18733).shuffle(sound)
        point.extend(r for r in sound[:280] if key(r["fen"]) not in test_keys)
        all_pairs=tr_pairs+list(r for r in old_pairs[:90] if clean(r))
        x,b,_,y=matrix(point,table)
        dev=matrix([r for r in training if r["game"] in dev_games],table)
        tr=pair(all_pairs);dv=pair(dv_pairs)
        prior=json.loads(BASELINE.read_text())
        assert prior["gain"]==1
        initial=[np.asarray(prior["weights"],dtype=np.float32).T,
                 np.asarray(prior["bias"],dtype=np.float32),
                 np.asarray(prior["output"],dtype=np.float32)]
        old=evaluate(dev,dv,initial)
        objective=lambda r:.55*r["mae"]+.35*r["near_mae"]+.15*r["pair_gap_mae"]-16*r["pair_accuracy"]
        selected=objective(old),initial,None,old
        for lr in (.0007,.0018):
            for penalty in (.09,.27):
                for pw in (.15,.4):
                    params=[a.copy() for a in initial]
                    m=[np.zeros_like(a) for a in params];v=[a.copy() for a in m]
                    step=0;rng=np.random.default_rng(122093)
                    for epoch in range(1,25):
                        for ids in np.array_split(rng.permutation(len(x)),12):
                            step+=1
                            predict=raw(x[ids],params)[-1]
                            diff=predict-(y[ids]-b[ids])/300
                            close=np.where(abs(y[ids])<=150,1.25,1.)
                            g0=grad(x[ids],params,np.clip(diff,-.5,.5)*close/len(ids))
                            pick=rng.integers(0,len(all_pairs),max(16,len(ids)//2))
                            good,bad=([block[j][pick] for j in (0,1,3)] for block in tr)
                            # White-oriented signed delta; good may be for Black.
                            pred_gap=raw(good[0],params)[-1]-raw(bad[0],params)[-1]+(good[1]-bad[1])/300
                            delta=np.clip(pred_gap-(good[2]-bad[2])/300,-.85,.85)*pw/len(pick)
                            a1=grad(good[0],params,delta);a2=grad(bad[0],params,-delta)
                            for j in range(3):
                                g=g0[j]+a1[j]+a2[j]+penalty*(params[j]-initial[j])
                                m[j]=.9*m[j]+.1*g
                                v[j]=.999*v[j]+.001*g*g
                                params[j]-=lr*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
                        if epoch not in (6,12,18,24): continue
                        result=evaluate(dev,dv,params)
                        if objective(result)<selected[0] and result["near_mae"]<=old["near_mae"]+1:
                            selected=(objective(result),[p.copy() for p in params],
                                      dict(epoch=epoch,rate=lr,anchor=penalty,pair_weight=pw),result)
        _,candidate,recipe,new_dev=selected
        print("Frozen weights using development only:",recipe,flush=True)
        model={**prior,"weights":candidate[0].T.round(7).tolist(),"bias":candidate[1].round(7).tolist(),
               "output":candidate[2].round(7).tolist(),"disagreement_round":recipe}
        (ROOT/"model/neural-value-disagreement.json").write_text(json.dumps(model,indent=2)+"\n")
        cfg=json.loads((ROOT/"neural-value-forcing.json").read_text())
        cfg["value_head"]="model/neural-value-disagreement.json"
        (ROOT/"neural-value-disagreement.json").write_text(json.dumps(cfg,indent=2)+"\n")
        # Only label and evaluate this pack once the candidate is frozen.
        used={key(r["fen"]) for r in point+training}
        used.update(key(r[k]["fen"]) for r in raw_pairs+all_pairs for k in ("good","bad"))
        test_pairs=[r for r in make_pairs(a,"test",hold,True,225,config)
                    if not any(key(r[k]["fen"]) in used for k in ("good","bad"))]
    assert not ({key(r["fen"]) for r in hold}&used)
    assert len(test_pairs)>=16,len(test_pairs)
    test=matrix(hold,table);tp=pair(test_pairs)
    report={"recipe":recipe,"static_training_positions":len(point),
            "new_training_pairs":len(tr_pairs),"actual_engine_disagreements":sum(
                r["kind"]=="actual_engine_disagreement" for r in tr_pairs),
            "development":{"incumbent":old,"candidate":new_dev},
            "fresh_test":{"incumbent":evaluate(test,tp,initial),"candidate":evaluate(test,tp,candidate)}}
    (DATA/"disagreement-value-results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    main()
