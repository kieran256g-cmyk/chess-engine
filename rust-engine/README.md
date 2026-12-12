# Kieran Chess: Rust engine

On Windows, the Rust engine and Python self-play loop share a CPU budget of **20%** by default. They use the same logical processors, rounding down to whole processors with a minimum of one (3 of 16 here). Self-play also caps worker count. Set `$env:CHESS_CPU_PERCENT = "0"` to disable this limit or use an integer from 1 to 100 before launching. This limits processor affinity within one Windows processor group. It does not limit unrelated programs.

The engine plays standard chess via UCI or in a terminal. Rust runs search, feature extraction, linear fitting and NNUE training. Python coordinates [self-play and challenger matches](SELFPLAY.md), manages compressed data and saves results. The Rust executable runs standalone for play.

## Build and play

From this directory, with a recent stable Rust toolchain:

```text
cargo build --release --locked
cargo run --release --locked -- --config config.json --play
cargo test --release --locked
```

In a UCI GUI, point at `target/release/kieran-chess` (Windows: `target/release/kieran-chess.exe`). Add `--config` and the full path to [config.json](config.json) to use the tested profile. Model paths are relative to the config file. Launching without a profile uses the original bundled evaluator.

## Measured playing strength

The main profile uses [balanced-placement.json](model/balanced-placement.json). Each square combines 40% of the fitted teacher-quiet value with 60% of a material and placement estimate. This reduces the incentive to give up material for a preferred square. It also encourages passed pawns to advance and the king to become active in endings. The existing neural value head adds its correction. Search uses narrower probes, selective pruning and a 32,768-entry table.

Both release builds played each starting position with both colours against the previous profile at commit `f6cd6c4`. Each draw counts for half a point. All 224 games finished within the 300-ply limit. The Elo estimates describe **relative strength against that version** at these time controls. The intervals resample opening pairs. [Results by starting position](next-results/balanced-placement.json)

| Time per move | Starting positions | Wins / draws / losses | Score | Relative Elo (95% bootstrap interval) |
| --- | --- | --- | --- | --- |
| 25 ms | 80 near-equal positions, book off | 90 / 60 / 10 | 75.0% | +191 (+152 to +237) |
| 55 ms | 32 opening lines, book on | 43 / 16 / 5 | 79.7% | +237 (+163 to +338) |

## Feature switches

Edit [config.json](config.json), save and restart with `cargo run --release --locked -- --config config.json --play`. Change any boolean to `true` or `false`. For a UCI GUI, add `--config` and the full file path to the engine command. Send `position startpos moves e2e4` followed by `eval` to read the static score in centipawns for Black.

The [evaluation terms](../README.md#evaluation) use switches in the `evaluation` group. The fitted tables combine material and placement. The engine splits off each piece's average value so either term can be disabled. Disabling tapering selects the middlegame weights. Rust also controls pawn support, development, threats against pieces and tempo. The value head uses these switches to mask its corresponding inputs. If a profile supplies the evaluation group without a supporting learned model, handcrafted bonuses cover pawn structure, open files, development, mobility and king safety.

| Model switch | Effect |
| --- | --- |
| `tuned_weights` | Uses the fitted position model. Off selects handcrafted material, placement and bishop-pair values. |
| `endgame_conversion` | In favourable rook and queen endings, rewards bringing the king closer, restricting the enemy king and advancing passed pawns. Uses endgame phase and material. |
| `use_value_head` | Adds the existing neural correction trained for the fitted tables. Threat and tempo inputs apply to models that use them. |
| `nnue` | Adds the [incremental network](../README.md#learning). Self-play trains and stores a copy in the position model when enabled. This starts off. |
| `use_threat_eval`, `use_activity_eval` | Enable the separate threat or activity model at its configured path |
| `use_mate_detector` | Lets the detector trigger a proof search within the time budget |

Each neural model can infer patterns from other inputs. To isolate a handcrafted term, turn off the neural models and fitted tables first.

| Search switch | Effect |
| --- | --- |
| `iterative_deepening` | Searches increasing depths. Off goes directly to the selected depth. |
| `quiescence` | Searches tactical moves and check evasions for `qdepth` extra half-moves, subject to the optional extension below. |
| `check_evasions` | When `qdepth` runs out in check, follow legal replies through any number of counterchecks. Each line stops when the side to move is safe, the game ends, or the search is interrupted. Requires `quiescence`. |
| `alpha_beta` | Enables pruning. Turning it off also disables narrow-window probes and late move reduction. |
| `transposition_table` | Controls move hints and the optional `score_cache`. The compact setting limits score storage. |
| `move_ordering` | Master switch for move sorting, learned and tactical ranking, cutoff history and aggressive ordering |
| `learned_ordering`, `deep_ordering` | Use the move ranker and cutoff history respectively |
| `late_move_reduction` | Reduces depth for late quiet moves when the ranker is active |
| `null_move_pruning` | In a narrow search window, tests if the position still clears the cutoff after giving up a turn. Skips checks and positions with fewer than two non-pawn pieces besides the king. |
| `selective_pruning` | Uses shallow score margins to skip unlikely improvements and reduces late quiet moves more deeply. A reduced move that beats the current score gets another search. |
| `root_probe`, `pvs` | Try narrower search windows at the root or at deeper nodes |
| `root_reduction` | At depth 4 or more, shorten the root probe by one ply from move seven onward. Retry promising moves at full depth. Excludes checks, evasions, captures, promotions and positions with seven or fewer pieces. Requires `root_probe`. |
| `mate_distance_pruning` | Use the earliest possible mate for each side to tighten alpha-beta bounds. |
| `endgame_mate_scan` | With five or fewer pieces, scan non-capturing checks for immediate mate on entry to quiescence when `qdepth` is at least 2. This works independently of `horizon_checks`. |
| `use_opening_book`, `aggressive` | Choose book moves and favour active move ordering respectively |
| `use_tactical_model`, `tactical_verify` | Rank root tactics and optionally extend dangerous lines. Enable both for quiet threat verification. |
| `horizon_checks` | Adds selected checking moves at the tactical frontier. The probe-only setting requires tactical verification. |

Use the existing path fields to select model files. The `use_…` switches let you keep those paths when turning a model off. Older presets without an `evaluation` group retain their original scoring.

## What to change

- **Position scoring:** `model/position.json` is a fitted, two-phase linear piece-square evaluator. The material prior helps with rarely seen positions, but the learned weights score each nonterminal position. Board rules determine mates and draws.
- **Move ordering:** `model/move_order.json` is a separate pairwise logistic ranker. It ranks moves before search, not positions at the leaves. Turn it off with `learned_ordering: false`.
- **Search:** `src/search.rs` has iterative-deepening DFS, negamax alpha-beta, and a bounded tactical search. `late_move_reduction` lets it search quiet, lower-ranked moves one ply shallower; an apparent improvement gets a full-depth re-search. No legal move is rejected outright by either model. The transposition table caches move hints, not scores, to avoid reusing a score under different draw histories. Set `transposition_entries` to 0 to disable it.
- **Play budget:** `depth` controls untimed searches. UCI `go depth`, `go nodes`, `go movetime`, clock parameters, and `stop` are supported. An interrupted search uses the best move from the last completed depth. The benchmark has no opening book.

## Train or reproduce the matches

For self-play, see [Run the training loop](SELFPLAY.md#run-the-training-loop). The following commands cover the separate Stockfish teacher experiments.

Install Python packages `chess==1.11.2` and `numpy`. Use a Stockfish executable, not a Python package or GUI wrapper.

```text
python tools/train_position.py /path/to/stockfish
python tools/train_ranker.py /path/to/stockfish
cargo build --release --locked
python tools/bench.py --rust target/release/kieran-chess --baseline ../baseline-python --stockfish /path/to/stockfish --ms 55 --max-level 4
python tools/bench.py --rust target/release/kieran-chess --baseline ../baseline-python --stockfish /path/to/stockfish --ms 55 --elo 1800 2000 2200 2400 --openings 4 --max-plies 155
```

The training/validation split is by generated game. The move ranker uses the position model as one input, so retrain it when replacing the position model, or turn it off for an isolated evaluation experiment.

The skill ladder uses the same openings and both colours, a 55 ms budget for the tested engines, and Stockfish depth `max(6, level+2)`. Python uses the original search with an external iterative time-budget wrapper. The Elo matches set Stockfish's `UCI_LimitStrength` and `UCI_Elo` and give both sides 55 ms per move. These are short engine tests, not human/platform ratings. Games still running at the ply cap are recorded as unfinished, not won or drawn. The PGNs and JSON files under `benchmark/` are the raw results.

Stockfish UCI details: https://official-stockfish.github.io/docs/stockfish-wiki/Stockfish-FAQ.html

## Optional tactics preset

Run `cargo run --release --locked -- --config tactics.json --play` or give a UCI GUI the argument `--config tactics.json`. Use an absolute config path if the GUI launches from a different folder. See `TACTICS.md` for how it works and the first A/B results.

## Opening book and aggressive preset

See [OPENING-BOOK.md](OPENING-BOOK.md) for the optional catalogue-based opening lookup, aggressive style profile, and from-move-one Stockfish match setup.

Optional forced-mate search: see [MATE-PROOF.md](MATE-PROOF.md).

Search speed and model experiments: [SPEED-AND-MODELS.md](SPEED-AND-MODELS.md).

Neural value evaluator: [VALUE-MODEL.md](VALUE-MODEL.md).

Faster deep-search presets: [DEEP-SEARCH-UPGRADE.md](DEEP-SEARCH-UPGRADE.md).
