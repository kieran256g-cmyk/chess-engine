# Self-play training

## Run the training loop

From the `rust-engine` directory on Windows, with Rust and Python 3.10 or newer installed, run:

```powershell
cargo build --release --locked
python -m pip install -r ../requirements.txt
python tools/selfplay_loop.py target/release/kieran-chess.exe selfplay/new-run --config config.json --depth 4 --nnue
```

On Linux and macOS omit `.exe`. Use a new output directory for each run. The default schedule uses 216 training games, seven workers and 24 paired openings. For a shorter test add `--games 64 --pairs 16 --max-rounds 1`. The round limit is optional. The usual promotion rule can stop the run earlier.

Edit [config.json](config.json) to select evaluation terms, search, opening book, move ordering and optional models. Without a command-line override the loop uses the profile's depth and NNUE setting. `--nnue` and `--no-nnue` override just that switch for the run.

| `evaluation.tuned_weights` | `evaluation.nnue` | What Rust trains |
| --- | --- | --- |
| true | false | Piece-square and bishop-pair weights plus adjustments for enabled positional features |
| false | true | The incremental network over a handcrafted base |
| true | true | Linear weights followed by the network on the remaining prediction error |
| false | false | Both trainers are disabled. Enable one before starting a run. |

Python freezes the selected profile and copies its model assets into the run directory. Both colours play the same champion during collection. The engine follows book moves when enabled and only searched moves supply training scores. Python coordinates workers, compresses games, sends raw games to the Rust executable with `--fit-selfplay`, and records the matches.

Rust splits by game into 70% training, 15% validation and 15% testing. Positions already present in an earlier split are excluded. Each split needs 100 positions. Finished games contribute both search scores and outcomes. Unfinished games contribute search scores only. Validation chooses the size of the linear update and the neural checkpoint. The test split supplies the reported errors. The existing value head, move ranker and other optional models stay frozen. The NNUE sees raw piece locations independently of the switches for explicit evaluation terms.

The challenger uses the same settings as the champion with a different position file. The file includes the fitted tables, feature adjustments and any trained NNUE, so the next round can load its parent without recompiling. Each opening is played with both colours. At least 32 completed games and **more than 60% outright wins** advance a challenger. At the stopping round, a challenger with more wins than losses and at least 32 completed games is saved as the strongest even if it misses the continuation threshold.

## Use a trained model

Keep `final-config.json`, `final-strongest.json` and `assets/` together. Run the selected model with:

```powershell
target/release/kieran-chess.exe --config selfplay/new-run/final-config.json --play
```

Pass the same profile to the loop with a new output directory to continue from it. Each run saves `summary.json`, the game archives, both per-round model configurations, the challenger and the arena PGN. Use `--initial-games path/to/games.json.gz` to reuse an existing first-round archive. Its search scores reflect the settings used when it was collected.

## Historical first run

Starting weights: the original Rust evaluator. Both sides of each training game used the same frozen snapshot. Training used the engine's own depth-4 search scores and the observed result of completed games, not Stockfish labels. The original learned move ranker and its inputs were held fixed.

The arena compared the trained challenger against the original from 24 starts with both colours, at depth 4. No opening book was used. The cap was 220 additional plies; unfinished games are excluded from the win-rate denominator.

| Round | Wins | Draws | Losses | Unfinished | Win rate | Continue? |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | 10 | 21 | 15 | 2 | 21.7% | No |

The promotion gate is **strictly more than 60% outright wins**. A promoted model seeds both sides of the next training round and the next challenger is then trained from that shared baseline. At the stopping round, the higher head-to-head scorer is retained, even if that challenger did not win often enough to continue. A tie or insufficient completed sample retains the incumbent.

The first fit used 10,342 sampled positions from 216 games, 207 of which finished. The challenger slightly improved prediction of those games' outcomes on unseen positions (Brier loss 0.09338 → 0.09101), but its error relative to the deeper self-search increased (68.0 → 82.9 score points) and it lost more arena games than it won. **The original weights remain the strongest tested and are still the default.**

The first run's weights, compressed training data, arena PGN and results are in `selfplay/`.
