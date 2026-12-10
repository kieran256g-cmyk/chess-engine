"""Learn to rank legal moves from Stockfish choices. Requires NumPy and chess."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random

import chess
import chess.engine
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = json.loads((ROOT / "model/position.json").read_text())
MID, END = map(np.array, (MODEL["middle"], MODEL["end"]))
TABLE = [np.round((MID * p + END * (24-p))/24) for p in range(25)]
VALUES = (0, 100, 320, 330, 500, 900, 0)


def evaluate(board):
    phase = min(24, sum(board.pieces_mask(p, True).bit_count() * v
                   + board.pieces_mask(p, False).bit_count() * v
                   for p, v in enumerate((0, 0, 1, 1, 2, 4, 0)) if p))
    t = TABLE[phase]
    score = 0
    for color in (True, False):
        sign = 1 if color else -1
        score += sign * t[-1] * (len(board.pieces(3, color)) >= 2)
        for p in range(1, 7):
            for sq in board.pieces(p, color):
                score += sign * t[64*(p-1) + (sq if color else sq ^ 56)]
    return score if board.turn else -score


def center(sq):
    return 14 - abs(2 * chess.square_file(sq) - 7) - abs(2 * chess.square_rank(sq) - 7)


def features(board, move, current):
    f, t = move.from_square, move.to_square
    piece = board.piece_type_at(f)
    captured = board.piece_type_at(t) or (1 if board.is_en_passant(move) else 0)
    castle = board.is_castling(move)
    color = board.turn
    board.push(move)
    result = np.array([(-evaluate(board) - current) / 200, VALUES[captured] / 900,
                       VALUES[piece] / 900 if captured else 0,
                       VALUES[move.promotion or 0] / 900, float(board.is_check()),
                       float(castle), (center(t)-center(f)) / 14,
                       float(piece in (2, 3) and f//8 == (0 if color else 7)),
                       float(piece == 1 and abs(t-f) == 16)])
    board.pop()
    return result


def collect(args):
    path, seed = args
    rng = random.Random(seed)
    games = []
    with chess.engine.SimpleEngine.popen_uci(path) as sf:
        for i in range(18):
            board = chess.Board()
            game = []
            for ply in range(65):
                if board.is_game_over(claim_draw=True):
                    break
                moves = list(board.legal_moves)
                if len(moves) > 1 and ply >= 7 and ply % 5 == i % 5:
                    best = sf.play(board, chess.engine.Limit(depth=7)).move
                    current = evaluate(board)
                    game.append((np.array([features(board, m, current) for m in moves]), moves.index(best)))
                else:
                    best = sf.play(board, chess.engine.Limit(depth=3)).move
                board.push(rng.choice(moves) if ply < 4 or rng.random() < .14 else best)
            games.append(game)
    return games


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stockfish")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        games = [g for group in pool.map(collect, [(args.stockfish, i+8630) for i in range(args.workers)]) for g in group]
    random.Random(19).shuffle(games)
    split = len(games)//5
    train = [item for game in games[split:] for item in game]
    validation = [item for game in games[:split] for item in game]
    rows = np.array([a[i]-v for a, i in train for j, v in enumerate(a) if j != i])
    # Pairwise logistic loss: a teacher-preferred move should rank ahead of alternatives.
    w = np.zeros(rows.shape[1])
    for _ in range(400):
        gradients = 1 / (1 + np.exp(np.clip(rows @ w, -30, 30)))
        w += .6 * (rows.T @ gradients / len(rows) - .002 * w)
    accuracy = np.mean([np.argmax(a@w) == i for a, i in validation])
    model = {"version": 1, "teacher": "Stockfish depth 7", "training_positions": len(train),
             "validation_positions": len(validation), "validation_top1": round(float(accuracy), 4),
             "weights": w.round(6).tolist()}
    (ROOT / "model/move_order.json").write_text(json.dumps(model, indent=2) + "\n")
    print(model)


if __name__ == "__main__":
    main()
