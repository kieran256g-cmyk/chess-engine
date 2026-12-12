"""Fit the tapered evaluator from teacher scores; requires NumPy and Stockfish."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import sys

import chess
import chess.engine
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import FEATURES, MAX_PHASE, MODEL, PIECE_VALUES, bishop_pair, phase, piece_masks


def collect(args):
    path, seed, batches = args
    rng = random.Random(seed)
    games = []
    with chess.engine.SimpleEngine.popen_uci(path) as fish:
        fish.configure({"Threads": 1, "Hash": 16})
        for game_id in range(batches):
            board = chess.Board()
            samples = []
            for ply in range(100):
                if board.is_game_over(claim_draw=True):
                    break
                if ply >= 8 and ply % 5 == game_id % 5:
                    s = fish.analyse(board, chess.engine.Limit(depth=8))["score"].white()
                    cp = s.score()
                    if cp is not None and abs(cp) <= 850:
                        samples.append((board.fen(), cp))
                moves = list(board.legal_moves)
                if ply < 6 or rng.random() < 0.20:
                    # Explore plausible alternatives without relying on a single opening.
                    chosen = rng.choice(moves)
                else:
                    chosen = fish.play(board, chess.engine.Limit(depth=3)).move
                board.push(chosen)
            games.append(samples)
    return games


def row(board):
    masks = piece_masks(board)
    x = np.zeros(FEATURES)
    for i, mask in enumerate(masks):
        for color in (chess.WHITE, chess.BLACK):
            for sq in chess.scan_forward(mask & board.occupied_co[color]):
                x[64 * i + (sq if color else sq ^ 56)] += 1 if color else -1
    x[-1] = bishop_pair(board)
    p = phase(masks) / MAX_PHASE
    return np.concatenate((x * p, x * (1 - p)))


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("stockfish")
    a.add_argument("--workers", type=int, default=6)
    a.add_argument("--games-per-worker", type=int, default=28)
    args = a.parse_args()
    groups = [(args.stockfish, 2217 + i, args.games_per_worker) for i in range(args.workers)]
    with ProcessPoolExecutor(args.workers) as pool:
        games = [g for group in pool.map(collect, groups) for g in group]
        # Keep every position from a game on the same side of the split.
    random.Random(713).shuffle(games)
    split = max(1, len(games) // 5)
    def dataset(gs):
        flat = [x for game in gs for x in game]
        return np.array([row(chess.Board(fen)) for fen, _ in flat]), np.array([cp for _, cp in flat])
    train, y = dataset(games[split:])
    val, truth = dataset(games[:split])
    # Material prior makes the model useful for pieces and squares rarely sampled.
    # Stockfish's UCI scale is normalized, so fit the offset from a smaller prior.
    prior = np.tile(np.r_[np.repeat([v * .72 for v in PIECE_VALUES.values()], 64), 20], 2)
    weights = prior + np.linalg.solve(
        train.T @ train + 12 * np.eye(len(prior)), train.T @ (y - train @ prior)
    )
    base_error = np.mean(np.abs(val @ prior - truth))
    model_error = np.mean(np.abs(val @ weights - truth))
    if model_error >= base_error:
        raise SystemExit("Learned weights did not improve held-out error")
    model = {"version": 1, "teacher": "Stockfish, depth 8, UCI score",
             "train_positions": len(y), "validation_positions": len(truth),
             "game_count": len(games), "material_prior_mae": round(float(base_error), 2),
             "learned_mae": round(float(model_error), 2),
             "middle": weights[:FEATURES].round(2).tolist(),
             "end": weights[FEATURES:].round(2).tolist()}
    MODEL.write_text(json.dumps(model, indent=2) + "\n")
    print(json.dumps({k: v for k, v in model.items() if k not in {"middle", "end"}}))


if __name__ == "__main__":
    main()
