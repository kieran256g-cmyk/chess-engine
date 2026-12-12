import gzip,json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

d=Path('teacher-results')
def read(p):return json.loads((d/p).read_text())
audit=read('split-audit.json')
fresh=read('fresh-position-results.json')
t=read('fresh-tactics-results.json')
a=read('arena-position-audit.json')
q=read('teacher-quiet-match.json')['summary']
fast=[a['teacher-fast-pairs-match'],a.get('refined-confirmation',dict(win=0,loss=0))]
fast_wins=sum(r['win'] for r in fast)
fast_losses=sum(r['loss'] for r in fast)
prev='teacher-fast-pairs' if fast_wins>fast_losses else 'original'
quiet=a['teacher-quiet-match']
confirm=a.get('quiet-confirmation',dict(win=0,draw=0,loss=0,unfinished=0))
combined={k:quiet[k]+confirm[k] for k in ('win','draw','loss','unfinished')}
candidate_wins=combined['win']>combined['loss'] and sum(combined[k] for k in ('win','draw','loss'))>=16
two_wins=quiet['win']>quiet['loss'] and confirm['win']>confirm['loss']
if candidate_wins and q['incumbent']==prev:
    selected='teacher-quiet'
else:
    selected=prev
report={"selected":selected,"supersedes_unaudited_pick":True,
        "rules":"Equal-time paired matches, drop both colours of any starting pair that hits a training position; exclude unfinished games from scored results.",
        "fresh_eval_positions":audit["fresh"],"fresh_tactical_pairs":t["fresh_tactical_pairs"],
        "quiet_model_incumbent":q["incumbent"],"quiet_combined_clean":combined,
        "quiet_won_both_clean_matches":two_wins,"games":a}
(d/'retained-evaluator.json').write_text(json.dumps(report,indent=2)+"\n")
if selected!='original':
    (d/'best-teacher.json').write_text(json.dumps({'position_model':f'{selected}.json'},indent=2)+'\n')
names={"teacher-structure-match":"Structure teacher vs original","teacher-attack-match":"Attack teacher vs original",
       "teacher-pairs-match":"Tactical-pair teacher vs original","teacher-fast-pairs-match":"Fast pairs vs original",
       "refined-confirmation":"Fast pairs vs original, new starts","teacher-quiet-match":"Quiet leaves vs "+q["incumbent"],
       "quiet-confirmation":"Quiet leaves vs original, independent confirmation"}
table='\n'.join(f"| {names.get(k,k)} | {v['win']} | {v['draw']} | {v['loss']} | {v['unfinished']} | {v['excluded_games']} |"
                for k,v in a.items())
text=f"""# Offline Stockfish teacher experiments

Stockfish 19 graded training positions and tactical move pairs offline. The Rust engine chooses all moves itself, with no Stockfish component at runtime. Same search and prior move ranker for each evaluator.

## Fresh testing

- {audit['training']} training positions, {audit['development']} development positions and {audit['fresh']} final test positions. The final set came from newly generated games with a distinct seed; there was no matching position key across splits.
- {t['train_pairs']} additional training move pairs. The {t['fresh_tactical_pairs']} fresh test move pairs were filtered so neither the parent nor either child matched a position used to fit a candidate.
- Arena starting positions were drawn from fresh games. Each engine played both colours in each pair with 55 ms per move. A postgame audit excluded both games of any pair that transposed into a training position after the opening prefix. Unfinished games are shown separately.

## Improvements and trade-offs

- Original held-out mean absolute error: **{fresh['stats']['original']['mae'] /100:.2f}** Stockfish points. Attack-feature teacher: **{fresh['stats']['teacher-attack']['mae']/100:.2f}**. Pair-augmented teacher: **{t['teacher_pairs_fresh_positions']['mae']/100:.2f}**.
- On fresh tactical pairs, the model with attack features ranked Stockfish's better alternative higher **{100*t['teacher_attack_tactical_order']:.1f}%** of the time, versus **{100*t['original_tactical_order']:.1f}%** for the original. This compares static scores for two moves, not overall engine playing strength.
- In a 21-position timed sample, the richer attack model reached median depth 5, versus 6 for the original. A more expensive or better calibrated evaluation did not automatically yield stronger games.

| Clean arena match | Candidate wins | Draws | Losses | Unfinished | Excluded games |
|---|---:|---:|---:|---:|---:|
{table}

The quiet model’s combined clean results were **{combined["win"]} wins, {combined["draw"]} draws and {combined["loss"]} losses**, with {combined["unfinished"]} unfinished.

Retained experimental evaluator: **{selected}**. The standard executable default was not overwritten; use `--config teacher-results/best-teacher.json` for the selected teacher evaluator if that file exists.

The raw results, game replays, audited totals, model weights, and source scripts are included. Training and testing use Python; the compilation and game runtime are Rust. See `tools/teacher_data.py`, `teacher_fit.py`, `teacher_pairs.py`, `teacher_refine.py`, `teacher_quiet.py`, and `audit_teacher_games.py` for the workflow.
"""
Path('TEACHER-TRAINING.md').write_text(text)
base=['Cargo.lock','Cargo.toml','README.md','RESULTS.md','SELFPLAY.md','TACTICS.md','TEACHER-TRAINING.md','config.json','tactics.json','tactics-order-only.json','deep-tactics.json','requirements-train.txt','.gitignore']
files=[Path(n) for n in base]+[p for path in ['src','model','tools','benchmark','tactics-results','teacher-results'] for p in Path(path).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
files += [Path('selfplay/round1-games.json.gz')]+[p for p in Path('selfplay/run').glob('*') if p.is_file() and not p.name.endswith('-config.json') and p.name not in ('final-champion.json','round-01-training.json.gz')]
target=Path('../../kieran-chess-teacher-tests.zip')
with ZipFile(target,'w',ZIP_DEFLATED) as z:
    for f in sorted(files): z.write(f,"kieran-chess-teacher-tests/rust-engine/"+f.as_posix())
    for f in sorted(Path('../../.runtime/baseline').glob('*.py')):
        z.write(f,"kieran-chess-teacher-tests/baseline-python/"+f.name)
    z.write('../requirements.txt','kieran-chess-teacher-tests/baseline-python/requirements.txt')
with ZipFile(target) as z:assert z.testzip() is None
print(report)
print('Verified',len(files)+4,'archive entries;',target.stat().st_size,'bytes')
