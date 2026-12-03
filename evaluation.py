"""Score a board using material and control of the four center squares."""

import chess

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

CENTER_SQUARES = (chess.D4, chess.E4, chess.D5, chess.E5)
CENTER_BONUS = 12


def evaluate(board: chess.Board) -> int:
    """Return centipawns from the perspective of the side to move."""
    score = 0
    for piece_type, value in PIECE_VALUES.items():
        white_count = len(board.pieces(piece_type, chess.WHITE))
        black_count = len(board.pieces(piece_type, chess.BLACK))
        score += (white_count - black_count) * value

    for square in CENTER_SQUARES:
        if board.is_attacked_by(chess.WHITE, square):
            score += CENTER_BONUS
        if board.is_attacked_by(chess.BLACK, square):
            score -= CENTER_BONUS

    return score if board.turn == chess.WHITE else -score
