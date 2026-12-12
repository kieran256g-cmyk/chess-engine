# Offline reward from searched moves

The objective is move choice, not static centipawn fit. For each training
position, every candidate evaluator runs the same Rust search to a fixed
depth. Stockfish 19 searches offline from each distinct move the programs
actually return, plus its own reference move. Each move is graded with the
same node budget from the side-to-move perspective. Its regret is the gap
to the highest of those scores, capped at 600 cp. Gaps over 125 cp receive
extra weight. This is finite-difference checkpoint selection, not a
runtime Stockfish dependency or a full reinforcement-learning system.

Successive generations keep the parent in contention. A candidate must
pass the historical 29...Bd4 regression and improve on a separate group
of development games before it can see the fresh qualification positions.
The test is game- and position-disjoint from both training and development.
An update is eligible for promotion only if the paired bootstrap interval
for improvement is above zero and it does not increase big misses.
A direct fixed-depth match provides a separate playing-strength check.

## Results

* Small updates improved the reward on their own training batches, but
  the original model won or tied on the first development comparison.
* The broader population selected a weight blend at development depth 6.
  On 87 unseen positions that candidate had mean move loss 26.11 cp versus
  26.74 for the existing forcing model. Both made three misses of 150 cp
  or more. The 95% game-cluster interval for the improvement was
  −9.55 to +12.22 cp. That is not enough evidence to promote it.

Use the two training scripts in `tools/` to reproduce checkpoint selection.
The second script expects the previous forcing and disagreement checkpoint
JSON files and the two packaged position sets. Sample runs used depth 4
for the small search, and depth 5/6 for the broader search and qualification.
The GPU is not required and Stockfish never runs inside the finished engine.

The held-out candidate also completed 24 direct clock-free, depth-six games
against the forcing model: **4 wins, 15 draws, 5 losses**. It is not the new
default. These were 12 colour-swapped lines withheld from the position
test. The finished PGNs are provided with the JSON selections and scores.
