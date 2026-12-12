# Stockfish 19 results

The full ladder starts from the normal starting position, with no moves supplied to either side. Each profile plays both colours once at every Stockfish skill setting from 0 through 8. The Rust engine has 55 ms per searched move; Stockfish searches at depth max(6, level+2). Unfinished games reached the 170-ply cap. Draws get no win credit.

| Profile | Wins | Draws | Losses | Unfinished | Median own moves from book |
|---|---:|---:|---:|---:|---:|
| No book | 4 | 6 | 4 | 4 | 0.0 |
| Standard book | 9 | 1 | 4 | 4 | 3.0 |
| Aggressive book | 6 | 1 | 6 | 5 | 3.0 |

The matched opening probe is a separate test: 20 openings per profile, first 12 moves, from move one, and checked by Stockfish 19. A flagged move was at least 2.0 Stockfish evaluation points behind the best alternative, with an available move at -2.0 or better. More serious candidates were rechecked at deeper search. One repeated opponent scheme was deliberately identical to the earlier book-off test; game continuations can vary.

| Profile | Flagged opening moves | Own moves from book | Flagged book moves |
|---|---:|---:|---:|
| No book | 4 | 0 | 0 |
| Standard book | 1 | 78 | 0 |
| Aggressive book | 4 | 73 | 0 |

The standard opening profile is the safer default choice among the book profiles. The aggressive profile is an optional style preference, not a strength claim. No line is played from the book after the first uncovered engine turn. The book can end after just a few moves when the opponent takes an unfamiliar route. Neither sample establishes an Elo rating.
