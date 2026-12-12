# Stockfish-only offline forcing-reply round

`neural-value-forcing.json` is an optional profile with the same search and
network shape as the current default. It initializes from the incumbent
sound-play evaluator, keeps the existing piece-square base, then fine-tunes
the neural weights with offline position labels and pairs of counterfactual
forcing lines. Each pair shows the incumbent model the best move and a close
inferior check/capture/promotion, including Stockfish's immediate reply in
both lines. The pair loss teaches the value gap, not a hardcoded tactic.
No Stockfish code or live calls are added to play.

## Independent results

- On 220 new sound-play positions, mean absolute error went from 134.86 to
  117.86 cp (12.6% lower); 95% game-bootstrap improvement 4.94–31.51 cp.
- On 154 positions within 150 cp of even, 98.25 to 88.04 cp (10.4% lower);
  improvement interval 2.22–18.77 cp.
- On 133 new forcing-reply pairs, the better continuation ranked above the
  alternative 115 times before and 117 after. That difference is small.
- All 486 Rust UCI outputs match Python within one cp.
- The native-only-loss snapshots were not training data. At depth six the
  new profile replaces 29...Bc6 with Stockfish's preferred 29...Bd4, but still
  misses both ...Kg7 at move 27 and ...Bxg2 at move 30. One tactical replay
  is not evidence that losses of this type are generally fixed.

Main train/dev/new test are game-disjoint, and checked for exact positions.
The optional games use separate source game IDs from the static/forcing
test. Results measure agreement with an offline teacher, not Elo.

## Reproduction

1. Run `accuracy_holdout.py` with Stockfish 19, `--sound --jobs 4`, training seed
   202612117421, limit 260, and output `fresh-forcing-training.json.gz`, then
   test seed 202612118027, limit 220, and output `fresh-forcing-test.json.gz`.
2. Run `forcing_value_pairs.py STOCKFISH_BINARY --jobs 4` followed by
   `refine_forcing_value.py` (set `OPENBLAS_NUM_THREADS=1`).
3. Run `bench_forcing_value.py ENGINE_RELEASE_BINARY --games` for exact Rust
   validation and the short paired arena, or omit `--games` for UCI only.
4. Run `export_forcing_cuda.py` to reproduce the frozen CPU/GPU data exchange
   format. It exports 32 normalized White-POV features, and one White-POV
   target residual divided by 300. See its manifest for symmetry and metadata.

At 30 ms per move, the candidate and incumbent traded four wins each with
five draws; 11 of the 24 games reached the 145-ply cap unfinished. The
head-to-head result is inconclusive, and the incumbent remains default.

## Clock-free play and size comparison

The trained 16-neuron profile beat the incumbent 6–3 with 15 draws in
24 finished games at fixed depth 6, no clock or ply cap, across 12 paired
opening lines. Both used identical search settings. This is encouraging
but not a large enough sample to establish an Elo gain.

A 24-neuron model trained on the same data did not improve the holdout:
118.14 cp vs 117.86 cp for the 16-neuron candidate, with the same 117/133
correct forcing-pair preferences. A small Linux release-evaluation check
measured 448 ns/eval for 24 neurons versus 375 ns/eval for the trained 16.
Prefer the 16-neuron model. That timing is an evaluator microbenchmark,
not a guaranteed full-search speedup on Windows.

The shipped profile was trained on the CPU. A separate Codex microbenchmark
ran CUDA on the RTX 4080 SUPER but did not train this model. The attempted
CUDA training transfer was halted; the GPU did not update these weights.

Use from the Rust engine folder:
```sh
cargo run --release -- --config neural-value-forcing.json --depth 6 --play
```
