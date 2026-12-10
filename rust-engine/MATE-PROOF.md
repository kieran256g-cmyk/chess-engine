# Forced-mate search

Try the opt-in profile from this directory:

```sh
cargo run --release -- --config mate-proof.json --play
```

Remove `--play` for UCI. Your aggressive opening-book profile remains the
default. The new profile keeps the same book and positional evaluator, with
**no mating-net score bonus**. Once out of book, its king-pressure detector
uses learned pattern weights to decide whether to ask the proof solver.

The solver increases depth by two plies at a time, searching checks and
forcing moves first. It still considers quiet attacks and **every** legal
defence. It can only report a forced mate when the search proves it. Draws
refute proof under the engine's conservative draw rules. No Stockfish process
is needed at runtime.

There is no fixed search-depth cap. The default proof budget is **5 seconds**
(including the time used to bank a fallback on a suspected position). With
UCI move time or clocks the smaller budget wins. If the search runs out of
time, the engine returns its normal move, not an unproven mating line.
The proof is interruptible with UCI `stop`. Fixed depth and node benchmarks
do not trigger the automatic proof. In UCI, `go mate` requests an explicit
proof without the detector or book, and `go mate 3` requests mate in at most
three moves. To deliberately opt out of the clock cap for analysis, set
`mate_time_ms` to 0 and run without a UCI clock limit.

Run `cargo test` for proof, defence, draw, and cancellation tests.
