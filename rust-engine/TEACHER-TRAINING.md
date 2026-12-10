# Offline Stockfish teacher experiments

Stockfish 19 graded training positions and tactical move pairs offline. The Rust engine chooses all moves itself, with no Stockfish component at runtime. Same search and prior move ranker for each evaluator.

## Fresh testing

- 4844 training positions, 869 development positions and 850 final test positions. The final set came from newly generated games with a distinct seed; there was no matching position key across splits.
- 672 additional training move pairs. The 150 fresh test move pairs were filtered so neither the parent nor either child matched a position used to fit a candidate.
- Arena starting positions were drawn from fresh games. Each engine played both colours in each pair with 55 ms per move. A postgame audit excluded both games of any pair that transposed into a training position after the opening prefix. Unfinished games are shown separately.

## Improvements and trade-offs

- Original held-out mean absolute error: **2.98** Stockfish points. Attack-feature teacher: **2.91**. Pair-augmented teacher: **2.91**.
- On fresh tactical pairs, the model with attack features ranked Stockfish's better alternative higher **63.3%** of the time, versus **47.3%** for the original. This compares static scores for two moves, not overall engine playing strength.
- In a 21-position timed sample, the richer attack model reached median depth 5, versus 6 for the original. A more expensive or better calibrated evaluation did not automatically yield stronger games.

| Clean arena match | Candidate wins | Draws | Losses | Unfinished | Excluded games |
|---|---:|---:|---:|---:|---:|
| Quiet leaves vs original, independent confirmation | 15 | 7 | 9 | 1 | 0 |
| Fast pairs vs original, new starts | 4 | 4 | 11 | 3 | 2 |
| Attack teacher vs original | 4 | 4 | 17 | 1 | 2 |
| Fast pairs vs original | 9 | 11 | 5 | 3 | 2 |
| Tactical-pair teacher vs original | 1 | 7 | 16 | 2 | 4 |
| Quiet leaves vs original | 11 | 5 | 8 | 4 | 2 |
| Structure teacher vs original | 2 | 6 | 16 | 2 | 2 |

The quiet model’s combined clean results were **26 wins, 12 draws and 17 losses**, with 5 unfinished.

Retained experimental evaluator: **teacher-quiet**. The standard executable default was not overwritten; use `--config teacher-results/best-teacher.json` for the selected teacher evaluator if that file exists.

The raw results, game replays, audited totals, model weights, and source scripts are included. Training and testing use Python; the compilation and game runtime are Rust. See `tools/teacher_data.py`, `teacher_fit.py`, `teacher_pairs.py`, `teacher_refine.py`, `teacher_quiet.py`, and `audit_teacher_games.py` for the workflow.
