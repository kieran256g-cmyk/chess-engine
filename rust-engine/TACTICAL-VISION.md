# Tactical vision: quiet threats after book

The engine now recognises quiet bishop, rook, and queen replies that line up against the king or queen through a single defender. When a risky move is about to become the best move, the optional tactical profiles re-search it 1–2 plies deeper. They do not cut other legal moves.

- `vision-lite.json`: extra verification with the existing ranker, without extra checks at the horizon.
- `vision-deep.json`: deeper verification and at most two quiet checks at the first quiescence frontier.
- `vision-probe.json`: the deeper profile but pays for extra horizon checks only inside the verification search.
- `postbook-control.json`: the prior aggressive expanded-book profile.

All profiles use the same selected evaluator and opening book. No Stockfish executable is needed for play. Every profile still scores mate highest and drawn positions zero.

In the observed `9.Qd2` example, the targeted profile switched to **9.Bd2**. Stockfish 19 graded the two moves at **-7.39** and **-0.55**, from White's point of view.

| Profile | Errors ≥2 eval points on 6 old losses | Mean gap on 24 unseen positions* | Timed wins–draws–losses | Unfinished |
|---|---:|---:|---:|---:|
| vision-lite | 3 | 1.12 | 7–12–5 | 0 |
| vision-deep | 1 | 0.97 | 5–12–5 | 2 |
| vision-probe | 1 | 0.97 | 5–9–7 | 3 |

*Versus Stockfish's best compared move, at equal requested depth 4, with selective verification where enabled. Control: three large errors on the six old losses, six on the 24 fresh positions, mean gap 1.00. These are move-quality checks, not full-game strength. The timed matches begin from colour-swapped fresh positions after the opening, with a 55 ms move budget on both sides, and separate starting seeds for the final probe.

The targeted profile repaired important tactical test positions, but the equal-clock test did not demonstrate a stronger general-purpose default. It remains an opt-in analysis profile.

A separate fixed-time position replay used 55 ms per move. On the 24 fresh positions, control made three ≥2-point errors and the targeted profile made five. In the six old losses, control made one and the targeted profile made zero. Both selected Bd2 on the Qd2 position at this time budget. The fixed-depth improvement is real on the replay but does not establish a fast-play upgrade.

Preferred `config.json`: **postbook-control**.

To try the targeted preset from the engine directory:

```text
cargo run --release --locked -- --config vision-probe.json --play
```

The report includes the unaltered match results and replays. To rerun, use `tools/test_vision.py` with a release engine and Stockfish 19. No Windows build is included.
