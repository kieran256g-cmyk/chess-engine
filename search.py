"""Depth-first negamax with iterative deepening, alpha-beta and quiescence."""
from collections.abc import Callable

import chess

from evaluation import PIECE_VALUES, TABLES, evaluate, learned_evaluate

MATE_SCORE = 100_000
INFINITY = MATE_SCORE + 1
Q_PLIES = 5


class _SearchInterrupted(Exception):
    """Unwind a search that was asked to stop."""


def find_best_move(
    board: chess.Board, depth: int, *, should_stop: Callable[[], bool] | None = None
) -> chess.Move | None:
    """Return the best move from the last completed depth, or a legal fallback."""
    if depth < 1:
        raise ValueError("Search depth must be at least 1.")
    position = board.copy()
    if position.outcome() is not None:
        return None
    moves = _root_moves(position)
    best_move = moves[0]
    for d in range(1, depth + 1):
        alpha, principal = -INFINITY, best_move
        ordered = [best_move, *(m for m in moves if m != best_move)]
        try:
            for move in ordered:
                position.push(move)
                try:
                    score = -_negamax(position, d - 1, -INFINITY, -alpha, 1, should_stop)
                finally:
                    position.pop()
                if score > alpha:
                    alpha, principal = score, move
        except _SearchInterrupted:
            break
        best_move = principal
        if alpha >= MATE_SCORE - d:
            break
    return best_move


def _terminal(board, ply):
    if not board.legal_moves:
        return -MATE_SCORE + ply if board.is_check() else 0
    if board.is_insufficient_material() or board.halfmove_clock >= 100:
        return 0
    # Threefold draws can be claimed in actual engine matches. Avoid history
    # scans when the reversible-move clock rules repetition out.
    if board.halfmove_clock >= 8 and board.is_repetition(3):
        return 0
    return None


def _negamax(board, depth, alpha, beta, ply, stop):
    if depth == 0:
        return _quiescence(board, alpha, beta, Q_PLIES, ply, stop)
    if stop is not None and stop():
        raise _SearchInterrupted
    terminal = _terminal(board, ply)
    if terminal is not None:
        return terminal
    best = -INFINITY
    for move in _ordered_moves(board):
        board.push(move)
        try:
            score = -_negamax(board, depth - 1, -beta, -alpha, ply + 1, stop)
        finally:
            board.pop()
        best = max(best, score)
        alpha = max(alpha, score)
        if alpha >= beta:
            break
    return best


def _quiescence(board, alpha, beta, remaining, ply, stop):
    if stop is not None and stop():
        raise _SearchInterrupted
    terminal = _terminal(board, ply)
    if terminal is not None:
        return terminal
    checked = board.is_check()
    if remaining <= 0:
        # At the hard cap, still resolve one forced check evasion instead of
        # treating the checked king as if it could pass.
        if not checked or remaining < 0:
            return evaluate(board)
    if checked:
        best = -INFINITY
        moves = _ordered_moves(board)
    else:
        best = evaluate(board)
        if best >= beta:
            return best
        alpha = max(alpha, best)
        tactical = (m for m in board.legal_moves if board.is_capture(m) or m.promotion)
        moves = _ordered_moves(board, tactical)
    for move in moves:
        board.push(move)
        try:
            score = -_quiescence(board, -beta, -alpha, remaining - 1, ply + 1, stop)
        finally:
            board.pop()
        best = max(best, score)
        alpha = max(alpha, score)
        if alpha >= beta:
            break
    return best


def _ordered_moves(board, moves=None):
    def priority(move):
        victim = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square)
        promotion = PIECE_VALUES.get(move.promotion, 0)
        if victim:
            attacker = board.piece_type_at(move.from_square)
            return 16 * PIECE_VALUES[victim] - PIECE_VALUES[attacker] + promotion
        return promotion
    return sorted(board.legal_moves if moves is None else moves, key=priority, reverse=True)


def _root_moves(board):
    moves = _ordered_moves(board)
    if TABLES is None:
        return moves
    ranks = {}
    for move in moves:
        board.push(move)
        try:
            ranks[move] = -learned_evaluate(board)
        finally:
            board.pop()
    return sorted(moves, key=ranks.__getitem__, reverse=True)
