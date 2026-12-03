"""Fixed-depth negamax search with alpha-beta pruning."""

from collections.abc import Callable

import chess

from evaluation import PIECE_VALUES, evaluate

MATE_SCORE = 100_000
INFINITY = MATE_SCORE + 1


class _SearchInterrupted(Exception):
    """Unwind a search that was asked to stop."""


def find_best_move(
    board: chess.Board,
    depth: int,
    *,
    should_stop: Callable[[], bool] | None = None,
) -> chess.Move | None:
    """Search up to depth half-moves and return the best move found so far."""
    if depth < 1:
        raise ValueError("Search depth must be at least 1.")

    # Keep the move history for repetition checks without changing the caller's board.
    position = board.copy()
    if position.outcome() is not None:
        return None

    moves = _ordered_moves(position)
    best_move = moves[0]
    best_score = -INFINITY

    for move in moves:
        position.push(move)
        try:
            # Only moves that can improve on the current score need a full search.
            score = -_negamax(position, depth - 1, -INFINITY, -best_score, 1, should_stop)
        except _SearchInterrupted:
            break
        finally:
            position.pop()

        if score > best_score:
            best_score = score
            best_move = move

    return best_move


def _negamax(
    board: chess.Board,
    depth: int,
    alpha: int,
    beta: int,
    ply: int,
    should_stop: Callable[[], bool] | None,
) -> int:
    if should_stop is not None and should_stop():
        raise _SearchInterrupted

    # Check terminal positions even at the search horizon.
    if not board.legal_moves:
        # The distance adjustment favors faster wins and slower losses.
        return -MATE_SCORE + ply if board.is_check() else 0
    if (
        board.is_insufficient_material()
        or board.is_seventyfive_moves()
        or board.is_fivefold_repetition()
    ):
        return 0
    if depth == 0:
        return evaluate(board)

    best_score = -INFINITY
    for move in _ordered_moves(board):
        board.push(move)
        try:
            # The score and the search bounds reverse when the other side moves.
            score = -_negamax(board, depth - 1, -beta, -alpha, ply + 1, should_stop)
        finally:
            board.pop()

        best_score = max(best_score, score)
        alpha = max(alpha, score)
        if alpha >= beta:
            break

    return best_score


def _ordered_moves(board: chess.Board) -> list[chess.Move]:
    """Try promotions and valuable captures early to find cutoffs sooner."""

    def priority(move: chess.Move) -> int:
        captured_piece = board.piece_type_at(move.to_square)
        if board.is_en_passant(move):
            captured_piece = chess.PAWN
        promotion_value = PIECE_VALUES[move.promotion] if move.promotion else 0
        captured_value = PIECE_VALUES[captured_piece] if captured_piece else 0
        return promotion_value + captured_value

    return sorted(board.legal_moves, key=priority, reverse=True)
