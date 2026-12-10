# Search-score cache, piece activity, and mating nets

## Search reuse

The old table stores move hints. The optional new one also stores an exact score or an alpha–beta bound when the compared tree was searched without late reductions. It checks the same board, requested depth, distance from root, half-move clock, reversible repetition signature, and search mode. It does not treat a shallow or reduced result as a proven deeper one. It distinguishes normal search from quiescence. Cache entries stay inside the search for the current move.

The first implementation saved nodes but ran slower. The compact profile uses a smaller table, skips cheap quiet nodes, and avoids caching stand-pat cutoffs. Strict search found the same score with the cache on and off on 16 positions. At depth 6 over 32 positions, the compact cache used **13.7% fewer median nodes** and **3.8% less median wall time** on the test system. This is a speed result, not an Elo increase.

## Evaluation

The same kind of piece can be worth more in an active position. The optional activity head scores usable squares and trapped pieces by piece type; it is added to, not substituted for, the existing position evaluator. The mating-net head learns from attackers working together, double-covered flight squares, and supported checks. A static net is only pressure: search still has to prove mate, and a drawn terminal position still scores zero.

On 150 unseen tactical pairs, agreement with the teacher rose from **47.3%** to **50.0%** with activity and **52.0%** with activity plus nets. This measures static preferences, not full-game performance.

## Matched games at 55 ms

The book is disabled only in these checks, which start from the same post-opening positions with colours swapped. Play presets retain the aggressive expanded book. The first activity and net trials compare against the first cache, while the compact combinations compare against the regular aggressive profile. The tactical retest compares against the compact cache without the tactical head.

| Tested profile | Wins | Draws | Losses | Unfinished |
|---|---:|---:|---:|---:|
| Score cache, first version | 6 | 8 | 6 | 4 |
| Compact cache | 7 | 8 | 9 | 0 |
| Piece activity vs cache-only | 9 | 7 | 7 | 1 |
| Activity and mating nets vs cache-only | 7 | 7 | 7 | 3 |
| Compact cache + existing tactical eval | 6 | 5 | 10 | 3 |
| Compact cache + activity | 3 | 8 | 9 | 4 |
| Compact cache + activity and mating nets | 4 | 11 | 5 | 4 |

A small speed gain and stronger results on some positions did not justify replacing the default fast-play preset. The new options are available individually:

- `score-cache-compact.json` for the lower-overhead cache.
- `score-cache-compact-activity.json` for the compact cache plus active-piece evaluation.
- `score-cache-compact-mating-nets.json` for those features plus mating-net pressure.

For example, from `rust-engine`:
```text
cargo run --release --locked -- --config score-cache-compact-mating-nets.json --play
```

The package includes Rust source, learned weights, reports and PGNs. No Windows executable is included.
