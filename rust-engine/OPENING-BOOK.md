# Opening book and aggressive play

The broad opening book starts with the CC0 [Lichess opening catalogue](https://github.com/lichess-org/chess-openings/tree/48a8c0e733facfdc9a3723fe882e51ec28014074): 3,865 named lines, all 500 ECO codes. Stockfish 19 scored the choices offline, and an independent batch of simulated openings populated 3,129 extra positions. The expanded book contains **11,276 positions**. All legal first moves and first replies have a lookup entry; it does not contain every possible chess variation after that.

```text
cargo run --release --locked -- --config opening-expanded.json --play
cargo run --release --locked -- --config aggressive-opening-expanded.json --play
```

Both presets use the tested quiet-position evaluator. The book is a lookup, not a live call to Stockfish. For each covered turn, the engine emits an opening-book marker and sends the move without starting a search. It searches normally at the first missing position or after the configured opening cap (24 half-moves by default), and stays out of book for that game. Explicit UCI infinite analysis bypasses the book.

The aggressive preset chooses a sharper book move from near-equal teacher choices when possible. After the book, it prioritises checks, central pawn breaks, captures, and plausible forcing sacrifices in the root move order. It still checks the opponent's response. The position evaluator and terminal scores are unchanged: mate outranks positional scores, and a terminal draw is zero. The ladder reports wins outright, not wins plus half-draws.

The original standard and aggressive book files without the independent expansion are kept for reproducing the initial ladder. For the larger first-to-last catalogue, use the `-expanded` configurations above. No arguments enable a book automatically.

## Reproduce

Install the Python dependencies in `requirements-train.txt`. Clone the pinned Lichess commit linked above into a local folder. Use the Stockfish 19 command-line binary.

```text
python tools/build_opening_book.py /path/to/chess-openings /path/to/stockfish opening/book.json
python tools/extend_opening_book.py opening/book.json /path/to/stockfish opening/book-expanded.json
cargo build --release --locked
python tools/test_opening_book.py target/release/kieran-chess /path/to/stockfish opening-expanded-results --standard-config opening-expanded.json --aggressive-config aggressive-opening-expanded.json --max-level 8
python tools/check_opening_blunders.py /path/to/stockfish
```

On Windows, add `.exe` to the engine path. A compiled Windows executable is not included in this source package.
