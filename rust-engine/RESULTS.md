# First-model benchmark

Stockfish 17.1, three or four opening pairs with both colours, and 55 ms per move for the tested engines. In the skill ladder, Stockfish used fixed depth `max(6, level+2)`. In the separate Elo comparison, Stockfish also had 55 ms per move and `UCI_LimitStrength=true`.

## Skill ladder

| Skill | Python W-D-L-U | Rust W-D-L-U |
| ---: | ---: | ---: |
| 0 | 1-1-3-1 | 6-0-0-0 |
| 1 | 1-1-3-1 | 4-1-0-1 |
| 2 | 0-1-4-1 | 3-0-0-3 |
| 3 | 0-2-3-1 | 4-0-0-2 |
| 4 | 0-1-4-1 | 4-0-0-2 |
| 5 | 0-0-4-2 | 2-2-0-2 |
| 6 | 0-3-3-0 | 2-0-0-4 |
| 7 | 0-1-5-0 | 0-0-1-5 |
| 7 (longer retest) | not run | 1-1-6-0 |
| 8 (longer test) | not run | 0-4-4-0 |

U = unfinished at the ply cap, excluded from scored results. The longer run used four openings and a 220-ply cap, and stopped at the first rung without a Rust win. A single win at level 7 is not a match win.

## Elo comparison

| Stockfish UCI_Elo | Rust wins | Draws | Losses | Unfinished |
| ---: | ---: | ---: | ---: | ---: |
| 1600 | 7 | 0 | 1 | 0 |
| 1800 | 2 | 2 | 2 | 2 |
| 2000 | 4 | 2 | 2 | 0 |
| 2200 | 1 | 1 | 3 | 3 |
| 2400 | 2 | 0 | 4 | 2 |

The 33 completed games give an Elo-equivalent estimate of **2,031** on this setup. If all 7 unfinished games counted as losses, the estimate would be 1,958; if they all counted as wins, it would be 2,155. Those are sensitivity checks, not a confidence interval. The sample is small, uses fixed openings, and is not a Chess.com, Lichess, or FIDE rating.

The position evaluator was fitted on 1,675 positions and evaluated on 421 positions from held-out games. The move ranker was fitted on 778 positions and evaluated on 194 positions from held-out games. The playing benchmark evaluates the whole Rust build, not the independent effect of either learned model.
