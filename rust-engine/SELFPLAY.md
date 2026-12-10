# Self-play evaluation: first run

Starting weights: the original Rust evaluator. Both sides of each training game used the same frozen snapshot. Training used the engine's own depth-4 search scores and the observed result of completed games, not Stockfish labels. The original learned move ranker and its inputs were held fixed.

The arena compared the trained challenger against the original from 24 starts with both colours, at depth 4. No opening book was used. The cap was 220 additional plies; unfinished games are excluded from the win-rate denominator.

| Round | Wins | Draws | Losses | Unfinished | Win rate | Continue? |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | 10 | 21 | 15 | 2 | 21.7% | No |

The promotion gate is **strictly more than 60% outright wins**. A promoted model seeds both sides of the next training round and the next challenger is then trained from that shared baseline. At the stopping round, the higher head-to-head scorer is retained, even if that challenger did not win often enough to continue. A tie or insufficient completed sample retains the incumbent.

The first fit used 10,342 sampled positions from 216 games, 207 of which finished. The challenger slightly improved prediction of those games' outcomes on unseen positions (Brier loss 0.09338 → 0.09101), but its error relative to the deeper self-search increased (68.0 → 82.9 score points) and it lost more arena games than it won. **The original weights remain the strongest tested and are still the default.**

## Run or inspect

```text
cargo build --release --locked
python -m pip install -r requirements-train.txt
python tools/selfplay_loop.py target/release/kieran-chess selfplay/new-run
```

On Windows, add `.exe` to the engine path. The first run's weights, compressed training data, arena PGN, and results are in `selfplay/`. The exploratory challenger is preserved separately and is not selected automatically.
