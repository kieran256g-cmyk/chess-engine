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

| File | Where to start |
| --- | --- |
| [`evaluation.py`](evaluation.py) | Edit `PIECE_VALUES` to change material values. Edit `CENTER_BONUS` to change the reward for controlling the center. |
| [`search.py`](search.py) | Change which moves are searched first or how the engine looks ahead. |
| [`engine.py`](engine.py) | Edit `DEFAULT_DEPTH` to change how many half-moves it searches by default. |

The evaluator scores the position for the side to move, in centipawns. A pawn is worth 100. The search tries legal moves and flips the score when the turn changes. Alpha-beta pruning skips replies that cannot improve the result.

## Connect a chess GUI

Set the engine command to your Python executable with the full path to `engine.py` as its argument. The engine uses fixed-depth search. It defaults to depth 3 and accepts `go depth N` to set depth for a search.

You can also start `python engine.py` and enter these UCI commands by hand.

```text
uci
isready
position startpos moves e2e4
go depth 3
```

Wait for `bestmove`, then type `quit` to exit.
