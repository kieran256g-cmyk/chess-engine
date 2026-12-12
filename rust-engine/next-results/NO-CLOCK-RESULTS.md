# Clock-free build comparison

All 96 games ended under chess rules. No wall clock, ply cap, engine
evaluation adjudication, or opening book selection after the seeded line
was used. Both players searched depth 6 before choosing a move. There were
12 distinct opening positions, including English, Old Indian, Sicilian,
Four Knights, French, Queen's Pawn and Ruy Lopez lines. Each build played
both colours in each line. At a given Stockfish strength setting, three
of the same openings were used by every build.

| Build | Benchmark Elo | Rough interval | W–D–L |
|---|---:|---:|---:|
| Deeper search, CPU-native | 2391 | 2141–2563 | 15–8–1 |
| Neural evaluator, before deeper pruning | 2300 | 2172–2421 | 14–7–3 |
| Deeper search, portable | 2215 | 2028–2391 | 14–4–6 |
| Classic aggressive | 2133 | 1884–2320 | 10–9–5 |

The intervals are clustered by opening and overlap. Stockfish's
`UCI_Elo` settings (1550, 1850, 2150, 2450) are nominal anchors. These
estimates are not calibrated player ratings and should not be compared
directly with the old 28 ms/move run. Stockfish deliberately uses a random
component when playing with a strength handicap (its `Skill::pick_best`
implementation). Running the same deeper engine with CPU-native compiler
flags doesn't itself make it play better at a fixed depth; the two
built versions had matched moves/scores/nodes on the prior parity suite.

The archived PGNs were replayed and confirmed to reach checkmate or a
claimable rule draw. The longest game lasted 375 half-moves. See the
opening list for the exact UCI move sequences and longest named prefixes.

A direct 24-game fixed-depth match on the same paired openings gave
the deeper-search build **4 wins, 13 draws and 7 losses** against
the pre-pruning neural build. All 24 PGNs validate to a chess result.
