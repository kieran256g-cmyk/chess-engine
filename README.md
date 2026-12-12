# Chess Engine Starter

A small Python chess engine built to be edited. It uses negamax with alpha-beta pruning to choose moves. [python-chess](https://python-chess.readthedocs.io/en/v1.11.2/) supplies the board, legal moves, and chess rules.

## Run it

From the repository root, use Python 3.10 or newer.

```sh
python -m pip install -r requirements.txt
python engine.py --play
```

You play White. Enter a move such as `e4` or `e2e4`, or type `quit` to exit.

## Change how it plays

For the Python engine, edit [features.json](features.json) and restart. Each switch accepts `true` or `false`. During terminal play, type `features` to see the current settings and use commands like `off king safety`, `on nnue` and `eval`. These commands apply to the current game. The Rust engine has its own [configuration and switches](rust-engine/README.md#feature-switches).

Try `python engine.py --original --play` for the original Python settings, or `--config my-settings.json` for a saved profile. Omitted keys and direct Python API calls use the original settings. Pass `options=Features.load()` to `evaluate` or `find_best_move` to use the file from Python.

### Evaluation

| Switch | What the score rewards or penalises |
| --- | --- |
| Material | Extra pieces at their usual values, with a pawn worth 100 centipawns |
| Center Control | 12 points per attacked square on d4, e4, d5 and e5 |
| Piece Square Tables | Placement based on piece type and square |
| Tapered Evaluation | Blends placement, passed pawn and king safety weights as pieces leave the board. Off uses middlegame values. |
| Mobility | Reachable squares for knights, bishops, rooks and queens, excluding friendly pieces |
| Bishop Pair | Keeping both bishops |
| Doubled Pawns | Each additional pawn on a file |
| Isolated Pawns | Pawns with no friendly pawn on either adjacent file |
| Passed Pawns | Progress of the leading pawn with no enemy pawn ahead on its own or adjacent files |
| King Safety | Friendly pawn cover and enemy pressure around the king |
| Open File Rooks | Rooks on files clear of pawns |
| Knight Outposts | Advanced, pawn-supported knights safe from enemy pawn challenges |

### Search

| Switch | What it does |
| --- | --- |
| Alpha Beta | Skips branches that cannot improve the result |
| Capture Ordering / Promotion Ordering | Each independently gives valuable captures or promotions priority |
| Move Ordering | Adds attacker cost, checks and castling to move priority |
| Quiescence | Extends up to four half-moves for captures, promotions and replies to check |
| Transposition Table | Reuses static scores and best-move hints within one search. Checks for draws and mate still run first. |
| Iterative Deepening | Searches each depth in turn and keeps the last complete result if interrupted |

### Learning

**Tuned Weights** applies the fitted multipliers in [tuned_weights.json](tuned_weights.json). **NNUE** adds a small neural correction from piece locations. Its 16 hidden units update incrementally as pieces change squares. Both switches start off and work independently. For the training setup, turn both on with the standard evaluation options enabled. The neural correction can still pick up patterns related to a disabled handcrafted term.

To train both files, install Rust and run `python train_weights.py --output trained` from the repository root. Python decompresses the labels and launches the release build. Rust extracts the features, fits the eleven weights and trains the small neural network on 4,844 Stockfish-labelled positions. It reports mean absolute error on 869 validation positions from separate games. Omitting `--output` replaces the two root weight files. Rebuild Rust to embed a new default network.

For training against the engine's own play, see [Rust self-play](rust-engine/SELFPLAY.md). That loop reads the Rust feature profile, runs challenger matches and saves a playable configuration for each run.

| File | Where to start |
| --- | --- |
| [`evaluation.py`](evaluation.py) | Edit `PIECE_VALUES` to change material values. Edit `CENTER_BONUS` to change the reward for controlling the center. |
| [`search.py`](search.py) | Change which moves are searched first or how the engine looks ahead. |
| [`engine.py`](engine.py) | Edit `DEFAULT_DEPTH` to change how many half-moves it searches by default. |

The evaluator scores the position for the side to move, in centipawns. A pawn is worth 100. The search tries legal moves and flips the score when the turn changes. Alpha-beta pruning skips replies that cannot improve the result.

## Connect a chess GUI

Set the engine command to your Python executable with the full path to `engine.py` as its argument. Each switch appears as a UCI checkbox. The engine defaults to depth 3 and accepts `go depth N` to set the search depth.

You can also start `python engine.py` and enter these UCI commands by hand.

```text
uci
isready
position startpos moves e2e4
eval
setoption name Center Control value false
eval
go depth 3
```

Wait for `bestmove`, then type `quit` to exit.
