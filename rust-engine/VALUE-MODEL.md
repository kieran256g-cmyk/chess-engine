# Neural position value

The evaluator uses a small clipped-ReLU network to add a bounded correction
to the current fast piece-square score. It learns interactions among material,
pawn structure, mobility, undefended pieces, king safety and game phase.
It uses no separate engine during play and cannot override terminal mate
or draw scores. The opening book, DFS framework and move ranker are unchanged.

## Try it

From the Rust engine directory:

```sh
cargo run --release -- --config neural-value.json --play
```

Use `neural-value-balanced.json` for the version trained to protect accuracy
in near-equal positions. Omit `--play` for UCI. The previous evaluator
is a config with the same `position_model` and no `value_head` field.

## Reproduce the tests

The network fits 5,513 training positions, including 675 quiet teacher
leaves, using only offline teacher scores. Hyperparameters are picked on
separate development games. Exact keys are checked for overlap. The new
test positions were labelled at 80,000 nodes per position by Stockfish 19.
Timed games use unseen opening pairs, both colours, and no book; their
starts come from different games than the static test. Python and Rust
inference agree within one score unit on every tested Rust holdout.

Scores are absolute errors against Stockfish's clipped numerical score,
not probabilities or FIDE Elo. Most positions in the first two test sets
are decisively unbalanced; compare the near-equal subset separately. A
larger and more varied match at longer time controls is needed to establish
playing strength. A richer evaluator also uses more CPU per position, so we
compare timed games, not just the static accuracy numbers.

Training tools: `tools/accuracy_holdout.py`, `tools/train_value_head.py` and
`tools/bench_value_head.py`. Read `accuracy-results/` for per-position
predictions, score distributions and PGN game replays.

## Selected default and limitations

The final `config.json` uses **neural-value-sound**, trained on an additional
474 positions sampled from more reasonable lines. It had 119.93 versus
137.21 average error in the last 400-position independent set (12.6% lower).
For the 317 positions scored within 150 units of equal by the teacher,
error fell from 96.90 to 90.72. Against the previous engine, it scored
14 wins, 13 draws and 3 losses, with 2 unfinished at 30 ms per move.
The old model is still available with `--config classic-value.json`.

The initial neural head won two matches but its static scores were worse
near equality and on the sound-play holdout. The sound-play variant balances
that tradeoff. It is not known how either model compares at much longer
time controls or on a full public rating ladder. For the new evaluator
together with mate-proof mode, use `--config mate-proof-neural.json`.

## Depth chooser and time

```sh
cargo run --release -- --config config.json --depth 5 --play
```

Type `depths` to show measured tiers, `depth 7` to choose a depth,
`depth next` to advance to the next measured tier, or `depth` to see the
current estimate. Times are per move after the book, not promises.
The terminal also reports the completed depth and actual search time.
In UCI set **Search Depth** (zero is automatic), or use `go depth N` to
override it for one search. UCI clock limits still apply. UCI also reports
actual elapsed time and accepts `estimate N`.

On 72 held-out positions the mean loss against Stockfish at depths
1, 2, 3, 4, 5, 6 and 7 was 61.85, 53.67, 51.17, 52.97, 38.43, 32.17 and
27.03 score units respectively. Depth 4 regressed slightly, so the tested
quick-choice ladder skips it; manual depth 4 remains available. At depths
5, 6 and 7, median move times were about 36, 132 and 402 ms respectively
on the reference computer. Deeper may still be worse on any individual
position; this is an observed trend on one set, not a guarantee. Depths
above 7 aren't measured.
