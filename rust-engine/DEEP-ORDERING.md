# Optional deeper search ordering

Run from `rust-engine`:

```sh
cargo run --release -- --config deep-ordering.json --depth 7 --play
```

The deep preset retains the incumbent evaluator, aggressive opening book,
first transposition hint, and all legal root moves. As it searches it learns
which quiet replies have already refuted another line, tries two recent
refutations early at each ply, and applies a bounded history bonus. At depth
4 and up, later root moves first get a full-depth narrow search to determine
whether they can beat the incumbent move. If they might, the engine
re-searches them at full width. Mate-range values and tactical-verification
modes bypass the root probe. The mates-only proof solver is separate.

On 40 distinct held-out games at depth 7, the median paired ratios were
0.748x nodes and 0.777x time. The mean move loss versus Stockfish's candidate
move scores was 45.60→43.62 centipawns, with 4 large errors both before and
after. 35/40 moves were unchanged. In a strict depth-6 check (LMR disabled),
all 12 moves and scores matched. Normal late-move reductions are
order-sensitive, so convergence and strength aren't guaranteed on a small
sample. The main config combines this approach with the compact score cache;
see DEEP-SEARCH-UPGRADE.md for the integrated checks. See `next-results/deep-search-both-*.json`
and `tools/bench_deep_ordering.py` for reproduction.
