"""Reproduce the optional Python weights and shared small NNUE from offline labels."""

import gzip
import json
from pathlib import Path

import chess
import numpy as np

from evaluation import WEIGHTS_PATH, breakdown
from features import Features
from nnue import HIDDEN, MODEL_PATH, SCALE

DATA = Path(__file__).parent / "rust-engine" / "teacher-results"


def dataset(split, options):
    with gzip.open(DATA / f"{split}-labelled.json.gz") as stream:
        rows = json.load(stream)["rows"]
    scores = []
    inputs = np.zeros((len(rows), 384))
    for i, row in enumerate(rows):
        board = chess.Board(row["fen"])
        terms = breakdown(board, options)
        sign = 1 if board.turn else -1
        scores.append([sign * value for value in terms.values()])
        for square, piece in board.piece_map().items():
            oriented = square if piece.color else chess.square_mirror(square)
            index = (piece.piece_type - 1) * 64 + oriented
            inputs[i, index] += 1 if piece.color else -1
    return list(terms), np.array(scores), inputs, np.array([row["cp"] for row in rows])


def fit_network(inputs, residual):
    """Fit a clipped, single-hidden-layer residual with regularized gradient descent."""
    rng = np.random.default_rng(342)
    weights = rng.normal(0, 0.045, (384, HIDDEN))
    output = rng.normal(0, 0.08, HIDDEN)
    target = residual.clip(-300, 300) / 100
    for _ in range(160):
        hidden = (inputs @ weights).clip(-1, 1)
        error = (hidden @ output - target).clip(-1.5, 1.5) / len(target)
        gradient = np.outer(error, output) * (np.abs(hidden) < 1)
        weights -= 0.25 * (inputs.T @ gradient + 0.008 * weights)
        output -= 0.25 * (hidden.T @ error + 0.02 * output)
    return np.rint(weights * SCALE).astype(int), np.rint(output * 100 * SCALE).astype(int)


def main():
    # Keep training independent of the player's current switches.
    options = Features(**{key: True for key in vars(Features()) if key not in ("nnue", "tuned_weights")})
    names, scores, inputs, truth = dataset("training", options)
    prior = np.ones(len(names))
    # Ridge regression around the hand-picked defaults, with robust downweighting of outliers.
    weights = prior
    for _ in range(8):
        influence = np.minimum(1, 150 / np.maximum(1, np.abs(scores @ weights - truth)))
        weighted = scores.T * influence
        weights = prior + np.linalg.solve(
            weighted @ scores + 500_000 * np.eye(len(names)), weighted @ (truth - scores @ prior)
        )
        weights = weights.clip(0.05, 2.5)
    weights = weights.round(5)
    neural, output = fit_network(inputs, truth - np.rint(scores * weights).sum(axis=1))
    _, validation, boards, actual = dataset("validation", options)
    tuned = np.rint(validation * weights).sum(axis=1)
    correction = np.rint((boards @ neural).clip(-SCALE, SCALE) @ output / SCALE**2)
    for name, estimate in [("Handcrafted", validation.sum(axis=1)), ("Tuned", tuned),
                           ("Tuned + NNUE", tuned + correction)]:
        print(f"{name} on {len(actual)} validation boards: {np.abs(actual - estimate).mean():.2f} cp MAE")
    WEIGHTS_PATH.write_text(json.dumps(dict(zip(names, weights.tolist())), indent=2) + "\n", encoding="utf-8")
    rows = ",\n".join("    " + json.dumps(row) for row in neural.tolist())
    MODEL_PATH.write_text(
        '{\n  "weights": [\n' + rows + '\n  ],\n  "output": ' + json.dumps(output.tolist()) + '\n}\n',
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
