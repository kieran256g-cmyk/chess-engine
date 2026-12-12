# CPU speed and build comparisons

Keep the normal release build for portability. On Windows, from a Rust
development environment run `./Build-Native.ps1` in PowerShell. It writes
a separate `target-native/release/kieran-chess.exe` build for the CPU that
compiled it. On Linux or macOS:

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release --target-dir target-native
```

Run the engine with `--config config.json` as usual. Do not distribute a CPU-native
binary to a computer that might lack the same CPU features. The Windows script
was not run on this Linux benchmark host.

On 28 positions, the CPU-native build matched the portable build's move,
score, and node count at depths 2 and 7. At depth 7 the median per-position
time ratio was 0.944, or about 6% less wall time; taken together the positions
used 9% less time. This was on the same AMD Linux host, not a Windows speed
guarantee. The hot-path benchmarks are in `next-results/hot-path-*.json`.

The memory experiments (packed score entries, stack buffers, and reusing
allocation space between searches) did not reproduce a clear depth-7
speedup. Reuse helped the shallow median by about 7%, but slowed the
paired median at depth 7 by about 3%. They were left out of the main code.
A separate Codex review of the experimental cache found no definite
correctness problem and recommended testing an interrupted search before
the next game. That regression test is in `tools/test_uci_lifecycle.py`.
The hot-path experiment and results are kept apart from production search.

No GPU was exposed to the test computer. This engine evaluates a small
model one position at a time along a dependent search; a GPU port would
need measurement with real hardware and enough independent work to batch.
There is no claimed GPU gain.

`tools/elo_builds.py` compares builds using paired colours and shared
openings, a fixed per-move time and several Stockfish UCI_Elo settings.
The resulting ratings reflect this one setup, not FIDE/online ratings or
a calibration of Stockfish's labels at this very short time control.

## Measured build ladder

Each build played 24 games at 28 ms/move, six per anchor (1550, 1850,
2150 and 2450 Stockfish UCI_Elo). The opening book was disabled and each
start was played with both colours. Wins/draws/losses are completed games;
unfinished games were excluded from the point estimate. The sample is
small, the confidence intervals overlap, and results are comparable only
within this test. JSON includes a sensitivity check treating unfinished
games as draws.

- Classic aggressive/book-era engine (book off): 1942 (5 W, 6 D, 6 L, 7 unfinished).
- Neural evaluator before deeper pruning: 1964 (9 W, 4 D, 9 L, 2 unfinished).
- Stronger deeper-search portable build: 2000 (9 W, 4 D, 9 L, 2 unfinished).
- Same stronger engine, CPU-native build: 2114 (8 W, 4 D, 6 L, 6 unfinished).

PGNs and the rating data are in `next-results/build-elo-ladder.{pgn,json}`.
