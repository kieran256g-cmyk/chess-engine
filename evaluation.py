"""Position scores in centipawns. A positive total favours the side to move."""

from functools import cache
import json
from pathlib import Path

import chess

from features import Features, ORIGINAL
from nnue import Accumulator

PIECE_VALUES = {
    chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
    chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0,
}
CENTER_SQUARES = (chess.D4, chess.E4, chess.D5, chess.E5)
CENTER_BONUS = 12
MAX_PHASE = 24
WEIGHTS_PATH = Path(__file__).with_name("tuned_weights.json")


def _tables(square: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Build middle/endgame bonuses from White's perspective, indexed by piece."""
    file, rank = chess.square_file(square), chess.square_rank(square)
    distance = abs(2 * file - 7) + abs(2 * rank - 7)
    center = 8 - distance
    home = int(rank == 0)
    middle = (
        0, 4 * (rank - 1) + center, 5 * center - 12 * home,
        3 * center - 10 * home, 15 * (rank == 6), center,
        18 * (home and file in (1, 2, 6)) - 8 * rank,
    )
    end = (0, 8 * (rank - 1), 4 * center, 2 * center, 10 * (rank == 6), center, 6 * center)
    return middle, end


SQUARE_TABLES = tuple(_tables(square) for square in chess.SQUARES)


def phase(board: chess.Board) -> int:
    units = (board.knights | board.bishops).bit_count()
    units += 2 * board.rooks.bit_count() + 4 * board.queens.bit_count()
    return min(MAX_PHASE, units)


def _pawn_masks(square: int, white: bool) -> tuple[int, int]:
    file = chess.square_file(square)
    adjacent = sum(chess.BB_FILES[f] for f in (file - 1, file + 1) if 0 <= f < 8)
    rank = chess.square_rank(square)
    ahead = chess.BB_ALL << (8 * (rank + 1)) if white else (1 << (8 * rank)) - 1
    return adjacent, ahead


PAWN_MASKS = {
    color: tuple(_pawn_masks(sq, color) for sq in chess.SQUARES) for color in chess.COLORS
}


def _side(board: chess.Board, color: bool, options: Features, middle: int) -> dict[str, int]:
    ours = board.occupied_co[color]
    pawns = board.pawns & ours
    enemies = board.pawns & board.occupied_co[not color]
    scores = {}
    if options.material:
        scores["material"] = sum(
            board.pieces_mask(piece, color).bit_count() * value
            for piece, value in PIECE_VALUES.items()
        )
    if options.center_control:
        scores["center_control"] = CENTER_BONUS * sum(
            board.is_attacked_by(color, sq) for sq in CENTER_SQUARES
        )
    if options.piece_square_tables:
        total = 0
        for piece in chess.PIECE_TYPES:
            for square in chess.scan_forward(board.pieces_mask(piece, color)):
                mg, eg = SQUARE_TABLES[square if color else chess.square_mirror(square)]
                total += mg[piece] * middle + eg[piece] * (MAX_PHASE - middle)
        scores["piece_square_tables"] = round(total / MAX_PHASE)
    if options.bishop_pair:
        scores["bishop_pair"] = 30 * ((board.bishops & ours).bit_count() >= 2)
    if options.mobility:
        mobile = ours & ~(board.pawns | board.kings)
        scores["mobility"] = 3 * sum(
            (board.attacks_mask(sq) & ~ours).bit_count() for sq in chess.scan_forward(mobile)
        )
    if options.doubled_pawns:
        occupied_files = sum(bool(pawns & file) for file in chess.BB_FILES)
        scores["doubled_pawns"] = -15 * (pawns.bit_count() - occupied_files)
    if options.isolated_pawns or options.passed_pawns:
        isolated = passed = 0
        for sq in chess.scan_forward(pawns):
            adjacent, ahead = PAWN_MASKS[color][sq]
            isolated += not (adjacent & pawns)
            file = chess.BB_FILES[chess.square_file(sq)]
            if not (ahead & ((adjacent | file) & enemies | file & pawns)):
                rank = chess.square_rank(sq if color else chess.square_mirror(sq))
                bonus = (0, 10, 15, 25, 40, 65, 100, 0)[rank]
                passed += round(bonus * (2 * MAX_PHASE - middle) / (2 * MAX_PHASE))
        if options.isolated_pawns:
            scores["isolated_pawns"] = -12 * isolated
        if options.passed_pawns:
            scores["passed_pawns"] = passed
    if options.open_file_rooks:
        scores["open_file_rooks"] = 20 * sum(
            not (chess.BB_FILES[chess.square_file(sq)] & board.pawns)
            for sq in chess.scan_forward(ours & board.rooks)
        )
    if options.knight_outposts:
        outposts = 0
        for sq in chess.scan_forward(ours & board.knights):
            adjacent, ahead = PAWN_MASKS[color][sq]
            defended = chess.BB_PAWN_ATTACKS[not color][sq] & pawns
            rank = chess.square_rank(sq if color else chess.square_mirror(sq))
            if 3 <= rank <= 5 and defended and not (adjacent & ahead & enemies):
                outposts += 1
        scores["knight_outposts"] = 25 * outposts
    if options.king_safety:
        king = board.king(color)
        safety = 0
        if king is not None:
            ring = chess.BB_KING_ATTACKS[king]
            shield = (ring & pawns & PAWN_MASKS[color][king][1]).bit_count()
            pressure = sum(board.is_attacked_by(not color, sq) for sq in chess.scan_forward(ring))
            safety = round((12 * shield - 10 * pressure) * middle / MAX_PHASE)
        scores["king_safety"] = safety
    return scores


@cache
def _weights() -> dict[str, float]:
    return json.loads(WEIGHTS_PATH.read_text(encoding="utf-8"))


def breakdown(board: chess.Board, options: Features = ORIGINAL,
              accumulator: Accumulator | None = None) -> dict[str, int]:
    middle = phase(board) if options.tapered_evaluation else MAX_PHASE
    us = _side(board, board.turn, options, middle)
    them = _side(board, not board.turn, options, middle)
    weights = _weights() if options.tuned_weights else {}
    scores = {key: round((value - them[key]) * weights.get(key, 1)) for key, value in us.items()}
    if options.nnue:
        scores["nnue"] = (accumulator or Accumulator()).score(board)
    return scores


def evaluate(board: chess.Board, options: Features = ORIGINAL,
             accumulator: Accumulator | None = None) -> int:
    return sum(breakdown(board, options, accumulator).values())
