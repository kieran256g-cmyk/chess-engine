# Optional value calibration

The current neural position model overstates some small advantages. A ten-weight
calibration corrects its output after the existing network: it learns different
corrections by advantage size and game phase, plus a small initiative adjustment.
It does not evaluate new chess features, search, or change the opening book.
Stockfish supplies offline labels only.

Use `--config neural-value-calibrated-gated.json` for the conservative version:
it gradually switches off the correction when either side has a sizeable
advantage or material imbalance. The stronger correction, which does not gate
on either condition, is available at `neural-value-calibrated.json` and is not
recommended as a default: it can degrade already-unbalanced positions.

The parameters were fit using earlier diagnostic packs. The holdout seed was
chosen before fitting and shares neither games nor exact position keys with
those packs. On 220 new sound-play positions the conservative version cut mean
absolute error from 125.56 to 115.68 teacher centipawns. On the 156 positions
the teacher marked within 150 cp of even, error went from 87.37 to 71.35.
These are errors against offline teacher labels, not Elo.

Reproduce with `tools/accuracy_holdout.py`, `tools/train_value_calibration.py
--gated` and `tools/bench_value_calibration.py target/release/kieran-chess
--gated`. Results and game evidence are in `accuracy-results/`.

On a separate 140-position mixed-play holdout with deliberately unsound starts,
gating did not improve overall MAE (171.19 to 173.93 cp; game-bootstrap 95%
interval for improvement −7.76 to +3.02 cp). Its 27 close positions went from
135.41 to 126.78 cp, but that sample was too small to distinguish it from noise.

The gated preset should remain optional for score analysis. In a small
color-swapped head-to-head at 25 ms per move, it won 2, drew 5, lost 6,
and 5 games were unfinished at the 140-ply cap. Improving static calibration
did not establish improved playing strength; the existing default is unchanged.
