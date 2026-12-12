# Training on longer Stockfish replies

This offline trial pairs a move chosen by the engine with a stronger
Stockfish move (or another plausible move), follows each line for four
to eight half-moves, and asks Stockfish to score the resulting boards
again. Leaf labels are not simply the scores of the original root position.
Candidates use the same 16-neuron evaluator shape and unchanged search.

The first, strict quiet filter retained only four pairs. Allowing defended
captures and reusing positions from a previous **training** pack (not its
test games) yielded 35 training pairs and 9 development pairs. This is
still a small dataset for varied defensive tactics. 25 training pairs
started from genuine engine misses. The selected checkpoint passed the
known 29...Bd4 regression.

At depth 6 on 105 fresh positions, mean teacher-rated loss per move was
26.14 cp for the forcing incumbent versus 43.22 cp for the candidate.
Large misses (at least 150 cp) rose from 2 to 7. The paired game-cluster
95% interval for improvement was -34.41 to -2.52 cp. In 24 clock-free
games on separate, colour-swapped starts, the trainee went **4 wins,
12 draws, 8 losses**. Every game finished under chess rules.

A concrete regression was White's 24.Rd7? in the logged FEN:
24...Bxb2 25.Qxb2 Qc6. At a separate 330k-node Stockfish recheck,
24.Rf4 was +0.05 and 24.Rd7 was -5.98 from White's perspective.

Keep the forcing model as default. The next training experiment should
collect many more real misses and model the opponent's **strongest
refutation**, instead of requiring both lines to settle before retaining
a training example. Keep measuring actual searched moves and independent
games. No model or default was promoted or pushed in this trial.
