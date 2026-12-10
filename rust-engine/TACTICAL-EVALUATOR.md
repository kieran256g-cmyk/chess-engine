# Tactical features in the evaluator

`threat-eval.json` keeps the existing opening and aggressive style but gives the position evaluator a compact learned correction for pins, available queen pins, attacks on queens, and potential knight forks. It uses bitboard features, not an extra search at every evaluated board. The original quiet-position weights are not replaced.

The nine features have separate middlegame and endgame coefficients learned from offline Stockfish 19 evaluations and better/worse move pairs. Each danger coefficient is constrained not to reward the exposed side, and the correction is capped. Training used 4,535 positions and 531 move pairs, with 141 separate development pairs. The 850 labelled test positions and 150 tactical test pairs were not used for fitting.

`threat-eval-probe.json` is the optional follow-up: when an otherwise promising move worsens the learned tactical score by 35 centipawn units, the search may verify it one ply deeper (two if it drops twice that much). This is the eval deciding when to request the extra check. `threat-eval.json` never does this extra probe. The main clock limits both profiles.

At the same requested depth 4, the eval-only profile replaced **9.Qd2?** with **9.Bd2** in the diagnosed replay, with 8,649 nodes versus 9,785. The average gap to Stockfish on the fixed historical set improved; on the 24 fresh move-choice positions the average gap worsened, with the same number of big errors. Across all 850 held-out position labels, absolute error decreased from 291.11 to 284.78 score units. On the 150 unseen move pairs the preference rate moved from 47.33% to 49.33%.

At 55 ms per move over 24 games each, the eval-only profile recorded **5 wins, 12 draws, 5 losses, 2 unfinished**; the eval-triggered probe recorded **5 wins, 9 draws, 9 losses, 1 unfinished**. Neither justified changing the fast-play default.

From the engine directory:

```text
cargo run --release --locked -- --config threat-eval.json --play
cargo run --release --locked -- --config threat-eval-probe.json --play
```

`config.json` still selects the aggressive expanded-book profile. The source, weights, trainer, test results and PGNs are included; no Windows executable is included.
