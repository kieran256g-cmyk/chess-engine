# Kieran Chess: Rust engine

The engine plays standard chess via UCI or in a terminal. Training is offline in Python; the Rust executable does not need Python or Stockfish to play.

## Build and play

From this directory, with a recent stable Rust toolchain:

```text
cargo build --release --locked
cargo run --release --locked -- --play
cargo test --release --locked
```

In a UCI GUI, point at `target/release/kieran-chess` (Windows: `target/release/kieran-chess.exe`). To use a custom configuration, add `--config config.json`. Paths in the config are relative to the config's location. Omitting model paths uses the bundled first model.

## What to change

- **Position scoring:** `model/position.json` is a fitted, two-phase linear piece-square evaluator. The material prior helps with rarely seen positions, but the learned weights score each nonterminal position. Board rules determine mates and draws.
- **Move ordering:** `model/move_order.json` is a separate pairwise logistic ranker. It ranks moves before search, not positions at the leaves. Turn it off with `learned_ordering: false`.
- **Search:** `src/search.rs` has iterative-deepening DFS, negamax alpha-beta, and a bounded tactical search. `late_move_reduction` lets it search quiet, lower-ranked moves one ply shallower; an apparent improvement gets a full-depth re-search. No legal move is rejected outright by either model. The transposition table caches move hints, not scores, to avoid reusing a score under different draw histories. Set `transposition_entries` to 0 to disable it.
- **Play budget:** `depth` controls untimed searches. UCI `go depth`, `go nodes`, `go movetime`, clock parameters, and `stop` are supported. An interrupted search uses the best move from the last completed depth. The benchmark has no opening book.

## Train or reproduce the matches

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

Native CPU build and speed checks: [CPU-SPEED.md](CPU-SPEED.md).
