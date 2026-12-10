# Speed and model experiments

The aggressive opening book, value model and default move-order policy are
unchanged. The Rust search now skips work that cannot affect its result:

* Try a previously successful legal move before ranking the rest. If it cuts
  off the search, there is no reason to rank the alternatives.
* For normal quiet moves, update the move-ordering piece-square score by the
  two changed squares. Captures, promotions and castling use the original
  full calculation.
* In quiescence, recognize ordinary captures by destination occupancy. Keep
  en passant and promotions. Don't evaluate a static position when in check
  and the search is going to look at all its evasions.

At depth 7 the optimized portable build matched **move, score and nodes on
36/36 positions**. Run time was 7.2% lower at the median (3.2% lower across
all measured time summed). A CPU-native build was 17.0% lower at the median
(13.1% summed) versus the old portable build, with the same 36/36 results.
Median time excludes two positions taking under 4 ms. Results are from one
Linux host, not a Windows performance guarantee and not an Elo estimate.

For an optional build optimized for the computer compiling it:

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

PowerShell: `$env:RUSTFLAGS = "-C target-cpu=native"` then
`cargo build --release`. Don't distribute a native build to other machines
unless their CPUs support the same instructions.

## Model trials

* **King-relative positional residual** (`king-distance.json`): fit extra
  king-distance and pawn-structure weights using Stockfish 19 scores
  offline. On 232 held-out positions, error rose from 264.50 to 269.40 cp
  in the teacher's units. Rejected as the default. It is an additive model
  inspired by the king-relative inputs discussed in
  [Stockfish's NNUE documentation](https://official-stockfish.github.io/docs/nnue-pytorch-wiki/docs/nnue.html),
  not Stockfish NNUE or a neural network itself.
* **Move policy** (`policy-v2.json`): reused the nine existing cheap features,
  trained on Stockfish's three best candidates, and separated move ordering
  from position scoring. On 221 held-out positions, the teacher's best move
  ranked first 16.3% vs 13.1%, and top three 27.6% vs 24.0%. The candidate
  went 8 wins, 14 draws, 10 losses at 24 ms per move in 16 colour-swapped
  starts with book off. Better ranking did not demonstrate better gameplay,
  so the existing move policy remains default. Separating policy from
  value is a useful idea also used in
  [Leela's design](https://lczero.org/dev/lc0/search/alphazero/); this engine
  retains DFS alpha-beta and does not run Leela or Stockfish at play time.

The tests use fresh positions separated from training by game set or exact
position keys. The arena starts were held outside both training and the new
labelled holdout. The small, very fast match cannot establish Elo. Replays
and raw fixed-depth results are in `speed-results/`. To rerun the timings,
use `tools/bench_speed.py OLD_BINARY NEW_BINARY OUTPUT --depth 7` with
`requirements-train.txt` installed.

## Principal variation search trial

`pvs.json` tries a one-point search window on less-promising lines; it
re-searches a line wide if it may change the best move. With late-move
reductions off, it matched all 36 scores at depth 6, used 3.9% fewer
nodes at the median, and ran 5.5% faster at the median. With the normal
late-move reductions on, it changed 2 of 36 depth-7 scores and took
1.2% longer in total. It's opt-in and unchanged in the default engine.
