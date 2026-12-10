# Optional tactical search preset

Use `--config tactics.json` for ranked tactical paths and one extra ply of verification on risky moves that could become the best move. Use `--config tactics-order-only.json` to test the move ordering alone. No config means the existing default. Neither preset changes the static position evaluator or rules out any legal move.

The ranker starts with the nine existing move features and adds four signals from the opponent's legal replies: number of checks, largest available capture, rough material gain from a capture, and mate in one. These are clues for prioritising search, not a proof a move is good. With verification on, a would-be best move allowing a check or a significant first-ply capture is re-searched one ply deeper once normal search reaches depth 3. This extra work is subject to the same time/node limit.

The model was fitted on 556 positions generated in self-play. Stockfish 19 scored a shortlist of candidate moves on each position; it is a teacher during training, not a runtime dependency. On 191 held-out positions, the share whose top-ranked candidate was within 0.25 of the best scored move in the shortlist rose from 28.8% to 49.7%. This is a shortlist metric, not a full-game win rate.

On the 15 selected turning points from the prior losing challenger, the preset improved its move by more than 0.30 Stockfish points in six positions, and none worsened by that amount. This is a targeted diagnostic set, not an independent strength rating. In game 27, the failed challenger switched from 23.Qa5 to 23.Qf5 with the preset. The corresponding Stockfish result moved from -7.41 to -0.17 on this replay's restricted-root comparison. The original position evaluator was unchanged.

In full-game A/B testing, the existing evaluator with tactics on scored **7 wins, 9 draws and 6 losses**, with **2 unfinished**, against the same evaluator with tactics off. Both played both colours from the same openings, at 45 ms per move. This is too small and close to establish an overall strength gain. The default stays off.

To retrain from the first self-play run and repeat the match:

```text
python -m pip install -r requirements-train.txt
python tools/train_tactics.py /path/to/stockfish selfplay/round1-games.json.gz model/tactics_order.json
python tools/test_tactics.py target/release/kieran-chess tactics.json tactics-results/new-run
```

On Windows, add `.exe` to the engine path. The recorded results and 24 game replays are in `tactics-results/`.

## Deep preset

`--config deep-tactics.json` targets depth 7 for untimed play. It keeps the same learned evaluator and tactics preset. Explicit UCI time or depth commands still take precedence.

On a 25-position comparison rated by Stockfish 19, depth 7 with tactics reduced the mean shortfall against the best engine-proposed move from 0.32 to 0.20 points compared with depth 6 with tactics. Median visited nodes rose from 161,120 to 538,771. Depth 8 did not improve on that result within the 1.2-million-node cap. These are positional checks, not a game win rate. Full results: `tactics-results/depth-sweep.json`.
