# Refutation training and king-safety experiments

The deployed default is still the 16-neuron forcing model. These are
experiments, not stronger releases.

- **More tactical training data.** Stockfish found two-ply continuations
  for the engine's move and an alternative. Retained 453 labelled pairs:
  285 involved real disagreements with the engine, and 834 leaf boards
  were still tactical. The chosen warm-start update retained the known
  29...Bd4 defense. On 112 unseen positions at depth 6, move loss was
  40.39 vs the incumbent's 39.96 cp, with seven big misses each.
  In 24 clock-free head-to-head games it scored 7 wins, 11 draws, 6 losses.
  The paired move-quality confidence interval crossed zero; do not promote.
- **Learned tactical features.** An additive head for king/queen pins,
  forks, and king exposure passed the known-loss guard. On 107 separately
  held-out depth-6 positions it increased big misses from 14 to 17 and
  mean move loss from 61.89 to 68.33 cp. Do not enable it by default.
- **Search controls.** Globally disabling the narrow probe increased big
  misses from 14 to 15 on the same 107-position set. A separate optional
  root guard disabled the probe only if the enemy queen already attacked
  squares around the king. On another 105 positions it increased big
  misses from 5 to 7. Neither policy was adopted.

Big misses mean a loss of at least 150 cp against the best of the moves
graded by Stockfish. Stockfish runs offline only. No change was pushed.
