# Model update and qualification

The local default `config.json` now selects the existing validated
`model/neural-value-forcing.json` evaluator. Search parameters and the opening
book are unchanged. The exact previous config is `neural-value-previous-default.json`.
The forcing model previously beat that reference 6 wins, 15 draws, 3 losses
at fixed depth 6 without a clock or move cap. Both have 16 hidden neurons.

Two candidates in the new offline Stockfish disagreement round **did not earn
promotion**:

* Full fine-tune: mean error on 300 fresh positions went 127.69 to 119.90 cp.
  In near-equal positions it went 98.10 to 81.00 cp. But the candidate lost the
  clock-free match, 2 wins, 17 draws, 5 losses. On the historical loss regression
  it replaced the good 29...Bd4 with the losing 29...Bb5.
* A 12.5% weight blend retained 29...Bd4. On a separate 240-position
  qualification pack, overall error went 113.03 to 111.79 cp. The blend still
  lost its clock-free comparison (3 wins, 14 draws, 7 losses).

This illustrates why matching a teacher's evaluation is an intermediate
metric, not a substitute for playing strength. Models used the same search
settings in each comparison. No playing-time calls to Stockfish are made.
No source was pushed as part of this round.
