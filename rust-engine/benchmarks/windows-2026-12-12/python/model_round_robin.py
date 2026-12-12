
"""Controlled Rust model round robin and staged switch screen."""
import copy
import csv
import datetime as dt
import hashlib
import itertools as it
import json
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import traceback

G = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).with_name("packages")))
import chess.pgn

ROOT = G / "NNUE-Retest-48dcc7d" / "source" / "rust-engine"
ENGINE = ROOT / "target" / "release" / "kieran-chess.exe"
CUTE = G.parent / "Cute Chess" / "cutechess-1.5.1-win64" / "cutechess-cli.exe"
RUN = Path(sys.argv[1]).resolve()
CONFIGS = RUN / "configs"
RESULTS = RUN / "matches"
BASE = "Sound"
CLOCK = "3+0.03"
MAIN_PROFILE = json.loads((ROOT / "config.json").read_text(encoding="utf-8-sig"))
MAIN_PROFILE["use_opening_book"] = False
for key, val in MAIN_PROFILE.items():
    if isinstance(val, str) and val.startswith(("model/", "opening/")):
        MAIN_PROFILE[key] = str(ROOT / val)

progress = {"status":"Preparing","start_utc":dt.datetime.now(dt.timezone.utc).isoformat(),"pid":os.getpid(),"games":0,"pairs":0}
pairs = []
configs = {}
excluded = {}
original_model_name = {
    "neural-value": "Original value", "neural-value-sound": BASE,
    "neural-value-balanced":"Balanced value",
    "neural-value-calibrated":"Calibrated",
    "neural-value-calibrated-gated":"Calibrated gated",
    "neural-value-forcing":"Forcing",
    "neural-value-disagreement":"Disagreement",
    "neural-value-disagreement-blend":"Disagreement blend",
    "neural-value-quiet-trajectory":"Quiet trajectory",
    "neural-value-refutations":"Refutations",
    "neural-value-search-reward":"Search reward",
}

def dump(name, data):
    target = RUN / name
    tmp = target.with_suffix(target.suffix+".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, target)

def update(**changes):
    progress.update(changes)
    progress["updated_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    dump("state.json", progress)

def set_options(base, changes):
    c = copy.deepcopy(base)
    for key, val in changes.items():
        if key.startswith("evaluation."):
            c["evaluation"][key.partition(".")[2]] = val
        else:
            c[key] = val
    return c

def register(name, c, preflight=True):
    path = CONFIGS / (re.sub(r"[^a-zA-Z0-9-]+","_",name) + ".json")
    path.write_text(json.dumps(c, indent=2), encoding="utf-8")
    if preflight:
        out = subprocess.run([str(ENGINE),"--config",str(path)], input="uci\nisready\nquit\n",
                             cwd=ROOT, text=True, capture_output=True, timeout=15,
                             creationflags=subprocess.CREATE_NO_WINDOW)
        if out.returncode or "uciok" not in out.stdout or "readyok" not in out.stdout:
            excluded[name] = (out.stdout + out.stderr).strip()
            dump("excluded.json", excluded)
            return False
    configs[name] = (path,c)
    return True

def pgn_games(path):
    with path.open(encoding="utf-8-sig",errors="strict") as f:
        while game := chess.pgn.read_game(f):
            yield game

def line_key(game):
    return tuple(m.uci() for m in itertools_take(16,game.mainline_moves()))

def itertools_take(count, seq):
    return it.islice(seq,count)

def openings():
    known_path = G/"Openings-100.pgn"
    known=[x for x in pgn_games(known_path)]
    old = {line_key(x) for x in known}
    rng=random.Random(38742)
    by = {x:[] for x in "ABCDE"}
    seen = set()
    for game in pgn_games(G/"tools"/"Opening suite"/"8moves_v3.pgn"):
        eco = game.headers.get("ECO",game.headers.get("Eco",""))
        if not eco or eco[0] not in by or len(by[eco[0]])>=45 or game.errors:
            continue
        line = line_key(game)
        if len(line)!=16 or line in old or line in seen:
            continue
        b=game.end().board()
        if b.is_game_over() or b.ply()!=16:
            continue
        seen.add(line)
        by[eco[0]].append(game)
        if all(len(p)>=45 for p in by.values()):
            break
    if any(len(v)<3 for v in by.values()):
        raise ValueError("Not enough fresh openings across all ECO groups")
    for group in by.values():
        rng.shuffle(group)
    def write(name,gs):
        path=RUN/(name+".pgn")
        path.write_text("\n\n".join(str(g) for g in gs)+"\n",encoding="utf-8")
        return path,[line_key(g) for g in gs]
    return {
        "models": write("openings-models",[by[k][0] for k in "ABCDE"]),
        "switches": write("openings-switches",[by[k][1] for k in "ABCDE"]),
        "combinations": write("openings-combinations",[by[k][2] for k in "ABCDE"]),
        "book": write("openings-book",known[:5]),
    }

def round_pair(a,b,stage,openings_,clock=CLOCK):
    number = len(pairs)+1
    prefix = RESULTS / f"{number:04d}-{stage}"
    pgn = prefix.with_suffix(".pgn")
    log = prefix.with_suffix(".log")
    book, legal_lines = openings_
    update(status="Running",stage=stage,match=[a,b],clock=clock)
    cmd=[str(CUTE),"-engine",f"name={a}",f"cmd={ENGINE}",f"dir={ROOT}","arg=--config",f"arg={configs[a][0]}",
         "-engine",f"name={b}",f"cmd={ENGINE}",f"dir={ROOT}","arg=--config",f"arg={configs[b][0]}",
         "-each","proto=uci",f"tc={clock}","-games","2","-rounds","5","-repeat","-concurrency","6",
         "-openings",f"file={book}","format=pgn","order=sequential","-pgnout",str(pgn),"fi"]
    with log.open("w",encoding="utf-8") as handle:
        x = subprocess.run(cmd, stdout=handle, stderr=subprocess.STDOUT, cwd=G,
                           timeout=360, creationflags=subprocess.CREATE_NO_WINDOW)
    contents=log.read_text(encoding="utf-8",errors="replace")
    if x.returncode or re.search(r"illegal move|disconnect|engine crashed|stalled|failed to start|not a valid", contents,re.I):
        raise RuntimeError(f"Match {a} vs {b} failed; see {log.name}")
    wins=draws=losses=0
    found=set()
    score_by_round={}
    for game in pgn_games(pgn):
        h=game.headers
        white = h["White"]==a
        rnd=int(h["Round"])
        if game.errors or h.get("TimeControl")!=clock or {h["White"],h["Black"]}!={a,b} or not 1<=rnd<=5 or (rnd,white) in found or line_key(game)!=legal_lines[rnd-1]:
            raise ValueError(f"Incorrect pair, clock or opening in {pgn.name}: {h}")
        found.add((rnd,white))
        result=h["Result"]
        if result=="1/2-1/2":
            draws+=1
            score=.5
        elif result in ("1-0","0-1"):
            won=white==(result=="1-0")
            wins+=int(won)
            losses+=int(not won)
            score=float(won)
        else:
            raise ValueError(f"Unfinished game in {pgn.name}")
        score_by_round[rnd]=score_by_round.get(rnd,0)+score
    if len(found)!=10:
        raise ValueError(f"Expected ten completed games in {pgn.name}; found {len(found)}")
    forfeits=[l for l in contents.splitlines() if l.startswith("Finished game") and re.search(r"timeout|loses on time",l,re.I)]
    item={"stage":stage,"a":a,"b":b,"W":wins,"D":draws,"L":losses,"score":wins+draws/2,"round_points":score_by_round,"clock_finishes":forfeits,"file":pgn.name}
    pairs.append(item)
    with (RUN/"matches.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps(item)+"\n")
    result_csv()
    update(games=len(pairs)*10,pairs=len(pairs),last_result=item)
    return item

def result_csv():
    with (RUN/"cross-table.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow(["stage","model_A","model_B","wins_A","draws","losses_A","points_A","clock_endings","PGN"])
        for p in pairs:
            w.writerow([p["stage"],p["a"],p["b"],p["W"],p["D"],p["L"],p["score"],len(p["clock_finishes"]),p["file"]])

def sort_models(names):
    rows={name:{"name":name,"W":0,"D":0,"L":0,"points":0.0,"matches":0} for name in names}
    for p in pairs:
        if p["stage"]!="models":
            continue
        for name,w,l,score in ((p["a"],p["W"],p["L"],p["score"]),(p["b"],p["L"],p["W"],10-p["score"])):
            q=rows[name]
            q["W"]+=w;q["D"]+=p["D"];q["L"]+=l;q["points"]+=score;q["matches"]+=1
    return sorted(rows.values(),key=lambda x:(-x["points"],x["name"].casefold()))

def switch_patch(key,value):
    if key=="use_opening_book":
        return {key:value, "opening_book":str(G/"Candidate-afe81d7"/"opening"/"book-gauntlet-extensions.json")}
    if key=="tactical_verify" and value:
        return {"use_tactical_model":True,key:value}
    if key=="horizon_checks_probe_only" and value:
        return {"use_tactical_model":True,"tactical_verify":True,"horizon_checks":True,key:value}
    return {key:value}

def main():
    update()
    open_sets=openings()
    model_choices={}
    for directory in (ROOT/"model",RUN/"imported-models"):
        for p in sorted(directory.glob("neural-value*.json")):
            label=original_model_name.get(p.stem,p.stem)
            model_choices[label]={"value_head":str(p)}
    model_choices.update({
        "Old quiet placement":{"position_model":str(ROOT/"model"/"teacher-quiet.json")},
        "King-distance (no value head)":{"position_model":str(ROOT/"model"/"teacher-king-distance.json"),"use_value_head":False},
        "Original placement":{"position_model":str(ROOT/"model"/"position.json")},
        "Bundled NNUE":{"evaluation.nnue":True},
        "No value head":{"use_value_head":False},
    })
    names=[name for name,changes in model_choices.items() if register(name,set_options(MAIN_PROFILE,changes))]
    if BASE not in names or len(names)<5:
        raise RuntimeError("Could not load main models")
    model_matches=list(it.combinations(names,2))
    random.Random(31987).shuffle(model_matches)
    keys=[(k,v) for k,v in MAIN_PROFILE.items() if isinstance(v,bool)] + [
        ("evaluation."+k,v) for k,v in MAIN_PROFILE["evaluation"].items() if isinstance(v,bool)]
    # A fixed upper bound: seven combo trials and three finalist matchups.
    update(status="Running",stage="models",models=names,excluded=excluded,model_pairs=len(model_matches),single_switches=len(keys),planned_games=10*(len(model_matches)+len(keys)+7+3))
    for a,b in model_matches:
        round_pair(a,b,"models",open_sets["models"])
        dump("model-ranking.json",sort_models(names))
    ranking=sort_models(names)
    winner=ranking[0]["name"]
    switches=[]
    for key,initial in keys:
        badge=f"{key} {'on' if not initial else 'off'}"
        patch=switch_patch(key,not initial)
        if not register(badge,set_options(MAIN_PROFILE,patch)):
            continue
        match=round_pair(badge,BASE,"switches",open_sets["book" if key=="use_opening_book" else "switches"])
        switches.append({"switch":key,"change":patch,"match":match})
        dump("switch-ranking.json",sorted(switches,key=lambda s:-s["match"]["score"]))
    # Screen interactions among the top three eligible switch changes on the winning model.
    # Book is a separate covered test; standalone model identity should not be disabled here.
    avoids={"use_opening_book","use_value_head","evaluation.nnue"}
    choices=[s for s in sorted(switches,key=lambda s:(-s["match"]["score"],s["switch"])) if s["switch"] not in avoids]
    champ=configs[winner][1]
    shortlist=[]
    for opt in choices:
        k=opt["switch"]
        before=champ["evaluation"].get(k.split(".")[1]) if k.startswith("evaluation.") else champ.get(k)
        if before!=opt["change"][k]:
            shortlist.append(opt)
        if len(shortlist)>=3:
            break
    combo_rows=[]
    for length in range(1,len(shortlist)+1):
        for group in it.combinations(shortlist,length):
            patch={k:v for opt in group for k,v in opt["change"].items()}
            label="Combo "+"+".join(str(shortlist.index(opt)+1) for opt in group)
            if not register(label,set_options(champ,patch)):
                continue
            m=round_pair(label,winner,"combinations",open_sets["combinations"])
            combo_rows.append({"label":label,"changes":patch,"match":m})
            dump("combination-ranking.json",sorted(combo_rows,key=lambda r:-r["match"]["score"]))
    strongest_combo=max(combo_rows,key=lambda r:r["match"]["score"],default=None)
    finalists=[winner,ranking[1]["name"]]
    finalists.append(strongest_combo["label"] if strongest_combo and strongest_combo["match"]["score"]>5 else ranking[2]["name"])
    # Use common clock and starts within this final confirmation mini-match group.
    for a,b in it.combinations(finalists,2):
        round_pair(a,b,"finalists",open_sets["combinations"],clock="10+0.1")
    dump("report.json",{"version":1,"build":"48dcc7d","clock":CLOCK,"models":ranking,"switches":sorted(switches,key=lambda s:-s["match"]["score"]),"combos":sorted(combo_rows,key=lambda s:-s["match"]["score"]),"finalists":finalists,"finalist_matches":[p for p in pairs if p["stage"]=="finalists"],"excluded":excluded,"completed_games":len(pairs)*10})
    update(status="Complete",stage="done",planned_games=len(pairs)*10,match=None)

if __name__=="__main__":
    try:
        main()
    except Exception as ex:
        (RUN/"error.txt").write_text(traceback.format_exc(),encoding="utf-8")
        update(status="Failed",error=str(ex))
        raise

