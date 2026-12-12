import json,statistics,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import chess,chess.engine
R=Path.cwd()
BIN=R/"target/release/kieran-chess"
SF=R/"../../.runtime/stockfish19/stockfish/stockfish-linux-x86-64-universal"
profiles={"control":"postbook-control.json","vision-lite":"vision-lite.json",
          "vision-deep":"vision-deep.json","vision-probe":"vision-probe.json"}
D=R/"vision-probe-results"
def job(case):
 b=chess.Board(case["fen"]);pick={}
 for name in profiles:
  with chess.engine.SimpleEngine.popen_uci([str(BIN),"--config",str(D/f"timed-{name}.json")]) as bot:
   r=bot.play(b,chess.engine.Limit(time=.055),info=chess.engine.INFO_ALL)
   pick[name]={"move":r.move,"san":b.san(r.move),"depth":r.info.get("depth",0)}
 with chess.engine.SimpleEngine.popen_uci(str(SF)) as fish:
  best=fish.analyse(b,chess.engine.Limit(nodes=325000))["pv"][0]
  all_moves=list(dict.fromkeys([best,*[v["move"] for v in pick.values()]]))
  info=fish.analyse(b,chess.engine.Limit(nodes=650000),root_moves=all_moves,multipv=len(all_moves))
  scores={i["pv"][0]:max(-900,min(900,i["score"].pov(b.turn).score(mate_score=1400))) for i in info}
  high=max(scores.values())
  for v in pick.values():v["gap"]=high-scores[v.pop("move")]
 return {"case":case["case"],"group":case["group"],"profiles":pick}
if __name__=="__main__":
 for name,p in profiles.items():
  v=json.loads((R/p).read_text());v.pop("opening_book",None)
  for k in ("position_model","tactical_model"):
   if k in v:v[k]=str((R/v[k]).resolve())
  (D/f"timed-{name}.json").write_text(json.dumps(v))
 positions=json.loads((D/"position-results.json").read_text())["positions"]
 with ProcessPoolExecutor(5) as p:rows=list(p.map(job,positions))
 summary={}
 for g in ("fresh","historical"):
  checks=[r for r in rows if r["group"]==g]
  summary[g]={name:{"gap":round(statistics.mean(x["profiles"][name]["gap"] for x in checks),1),
     "blunders":sum(x["profiles"][name]["gap"]>=200 for x in checks),
     "depth":statistics.median(x["profiles"][name]["depth"] for x in checks)} for name in profiles}
 print(summary,flush=True)
 print(next(r for r in rows if r["case"]=="level 6, white, move 9"),flush=True)
 (D/"timed-positions.json").write_text(json.dumps({"summary":summary,"positions":rows},indent=2)+"\n")
 for name in profiles:(D/f"timed-{name}.json").unlink()
