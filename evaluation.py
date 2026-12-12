"""Hand-written position scoring and an optional learned move-ordering model."""

import json
from pathlib import Path

import chess

PIECE_VALUES = {1: 100, 2: 320, 3: 330, 4: 500, 5: 900, 6: 0}
PHASE = (0, 0, 1, 1, 2, 4, 0)
MAX_PHASE = 24
FEATURES = 385  # six piece-square tables and the bishop pair
MODEL = Path(__file__).with_name("model.json")


def piece_masks(board):
    return (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings)


def phase(masks):
    return min(MAX_PHASE, sum(n * mask.bit_count() for n, mask in zip(PHASE[1:], masks)))


def bishop_pair(board):
    return int((board.bishops & board.occupied_co[True]).bit_count() >= 2) - int(
        (board.bishops & board.occupied_co[False]).bit_count() >= 2
    )


def load_weights():
    if not MODEL.exists():
        return None  # lets the offline trainer bootstrap a fresh checkout
    model = json.loads(MODEL.read_text())
    if model["version"] != 1 or any(len(model[k]) != FEATURES for k in ("middle", "end")):
        raise ValueError("Unsupported evaluation model")
    return tuple(tuple(round((m * p + e * (MAX_PHASE - p)) / MAX_PHASE)
                       for m, e in zip(model["middle"], model["end"]))
                 for p in range(MAX_PHASE + 1))


TABLES = load_weights()


def learned_evaluate(board: chess.Board) -> int:
    masks = piece_masks(board)
    white, black = board.occupied_co[True], board.occupied_co[False]
    if TABLES is None:
        raise RuntimeError("model.json is missing; run tools/train.py first")
    table = TABLES[phase(masks)]
    score = table[-1] * bishop_pair(board)
    for i, mask in enumerate(masks):
        base = 64 * i
        score += sum(table[base + sq] for sq in chess.scan_forward(mask & white))
        score -= sum(table[base + (sq ^ 56)] for sq in chess.scan_forward(mask & black))
    return score if board.turn else -score


def _square_score(piece, sq, endgame):
    """Hand-set positional terms, from White's side of the board."""
    file, rank = chess.square_file(sq), chess.square_rank(sq)
    center = 14 - abs(2 * file - 7) - abs(2 * rank - 7)
    central_file = 7 - abs(2 * file - 7)
    if piece == chess.PAWN:
        return rank * (8 if endgame else 3) + 2 * central_file + (12 if rank in (3, 4) and file in (3, 4) else 0)
    if piece == chess.KNIGHT:
        return 7 * center - 40 - (12 if rank == 0 else 0)
    if piece == chess.BISHOP:
        return 3 * center - (14 if rank == 0 else 0)
    if piece == chess.ROOK:
        return 2 * central_file + (22 if rank == 6 else 0)
    if piece == chess.QUEEN:
        return 2 * center - (10 if not endgame and rank >= 3 else 0)
    return 6 * center - 24 if endgame else -5 * center - rank * 6 + (24 if rank == 0 and file in (2, 6) else 0)


def _hand_table(p):
    middle = (0, 100, 325, 340, 500, 975, 0)
    end = (0, 120, 310, 335, 525, 990, 0)
    return tuple(
        round(((middle[piece] + _square_score(piece, sq, False)) * p
               + (end[piece] + _square_score(piece, sq, True)) * (MAX_PHASE - p)) / MAX_PHASE)
        for piece in chess.PIECE_TYPES for sq in chess.SQUARES
    )


HAND_TABLES = tuple(_hand_table(p) for p in range(MAX_PHASE + 1))
ADJACENT = tuple((chess.BB_FILES[f - 1] if f else 0) | (chess.BB_FILES[f + 1] if f < 7 else 0)
                 for f in range(8))
FRONT = {
    color: tuple(
        (chess.BB_FILES[chess.square_file(sq)] | ADJACENT[chess.square_file(sq)])
        & sum(chess.BB_RANKS[r] for r in
              (range(chess.square_rank(sq) + 1, 8) if color else range(chess.square_rank(sq))))
        for sq in chess.SQUARES
    ) for color in (True, False)
}
PASSED = (0, 4, 9, 18, 33, 58, 100, 0)


def _structure(board, color, p):
    mine, theirs = board.occupied_co[color], board.occupied_co[not color]
    pawns, enemy_pawns = board.pawns & mine, board.pawns & theirs
    score = 0
    for sq in chess.scan_forward(pawns):
        file = chess.square_file(sq)
        rank = chess.square_rank(sq) if color else 7 - chess.square_rank(sq)
        if not (ADJACENT[file] & pawns):
            score -= 13
        if not (FRONT[color][sq] & enemy_pawns):
            score += PASSED[rank] * (48 - p) // 48
    for file in chess.BB_FILES:
        n = (file & pawns).bit_count()
        if n > 1:
            score -= 14 * (n - 1)
        if not n and file & board.rooks & mine:
            score += 12 if file & enemy_pawns else 23
    if p >= 10:
        king = board.king(color)
        if king is not None:
            ahead = chess.square_rank(king) + (1 if color else -1)
            if 0 <= ahead < 8:
                f = chess.square_file(king)
                shield = chess.BB_RANKS[ahead] & (chess.BB_FILES[f] | ADJACENT[f])
                score += 11 * (shield & pawns).bit_count() * p // MAX_PHASE
    return score


def evaluate(board: chess.Board) -> int:
    """Hand-written centipawn score, from the side to move's perspective."""
    masks = piece_masks(board)
    p = phase(masks)
    table = HAND_TABLES[p]
    white, black = board.occupied_co[True], board.occupied_co[False]
    score = 27 * bishop_pair(board) + _structure(board, True, p) - _structure(board, False, p)
    for i, mask in enumerate(masks):
        base = i * 64
        score += sum(table[base + sq] for sq in chess.scan_forward(mask & white))
        score -= sum(table[base + (sq ^ 56)] for sq in chess.scan_forward(mask & black))
    return (score if board.turn else -score) + 8
