# Faster deep search

Three separate changes were tested. The default neural evaluation runs
in packed groups of four neurons. It preserves floating-point accumulation
order and weights. The packed and scalar builds returned identical moves,
scores and node counts on all 36 tested positions at both depths 6 and 7.

The main config now enables the faster deeper search. To choose depth 7:

```sh
cargo run --release -- --config config.json --depth 7 --play
```

This preset puts proven quiet cutoff moves earlier in search and gives
later root moves a narrow full-depth probe. A move that might improve the
incumbent gets a full-width re-search. It also reuses previously proved
search bounds through the compact score cache. With existing late-move
reductions, changes in ordering can still change some decisions; these
shortcuts aren't a guarantee of a stronger move in every position.
`depth-fast.json` uses packed evaluation and the compact score cache
without the new ordering. `deep-ordering.json` isolates the ordering and
probe changes without the compact score cache. `neural-value-sound.json` retains the
previous search settings with packed evaluation.

On 22 test positions at depth 7, the previous binary and main profile
had a median of 324 ms and 415,325 nodes; the combined deeper-search preset
had a median of 178 ms and 255,670 nodes (45% less wall time, 38% fewer
nodes). Its mean teacher move loss at 140 ms fell from 35.95 to 25.41
score units. This is a small fixed-position check, not Elo. The isolated
new ordering matched all moves and scores with late-move reductions
disabled in the 12-position strict check. Stockfish reported a much
greater depth at equal time in the comparison; depth numbers are not
directly comparable across different tree-search algorithms. In a separate
28-game, 40 ms colour-swapped comparison against the packed engine without
the pruning changes, the combined search won 13, drew 7, and lost 3; 5 were
unfinished. This short match supports enabling it, not an Elo claim.

The optional `neural-value-calibrated-gated.json` can be helpful for
analysis of close positions. On one 220-position sound-play set its
static error dropped 7.9% overall and 18.3% on near-equal positions.
It showed no clear overall gain on a separate mixed-play set and lost
the small timed match (2 wins, 5 draws, 6 losses, 5 unfinished).
It does not replace the main model. The default model's speed gain comes
from exact inference optimization, not from changing its scores.

Benchmarks: `next-results/`, `tools/compare_deep_search.py`,
`tools/bench_packed_value.py` and `tools/bench_deep_ordering.py`.

The refreshed chooser's separate 32-position timing sample has median
depth-5/6/7 times of approximately 19, 78 and 203 ms with the new default
(90th percentiles 33, 128 and 383 ms). These estimates exclude book and
optional forced mate proof. Different positions, CPUs and time controls
can differ substantially.
