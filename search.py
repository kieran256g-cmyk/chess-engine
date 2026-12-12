"""Negamax with optional iterative deepening and bounded tactical extensions."""

from collections.abc import Callable

import chess

from evaluation import PIECE_VALUES, evaluate
from features import Features, ORIGINAL
from nnue import Accumulator

MATE_SCORE = 100_000
INFINITY = MATE_SCORE + 1
QUIET_DEPTH = 4
TABLE_LIMIT = 65_536


class _SearchInterrupted(Exception):
    """Unwind a search that was asked to stop."""


def _key(board: chess.Board) -> tuple:
    return (board.pawns, board.knights, board.bishops, board.rooks, board.queens,
            board.kings, board.occupied_co[chess.WHITE], board.turn,
            board.castling_rights, board.ep_square)


def _ordered_moves(board: chess.Board, options: Features = ORIGINAL,
                   preferred: chess.Move | None = None, tactical_only: bool = False) -> list[chess.Move]:
    def priority(move: chess.Move) -> tuple[bool, int]:
        score = 0
        if options.capture_ordering and board.is_capture(move):
            victim = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square)
            score = PIECE_VALUES[victim]
            if options.move_ordering:
                score = 16 * score - PIECE_VALUES[board.piece_type_at(move.from_square)]
        if options.promotion_ordering and move.promotion:
            score += PIECE_VALUES[move.promotion]
        if options.move_ordering and not score:
            score = 50 * board.gives_check(move) + 20 * board.is_castling(move)
        return move == preferred, score

    moves = [m for m in board.legal_moves if not tactical_only or m.promotion or board.is_capture(m)]
    return sorted(moves, key=priority, reverse=True)


class _Search:
    def __init__(self, options: Features, should_stop: Callable[[], bool] | None):
        self.options = options
        self.should_stop = should_stop
        self.accumulator = Accumulator() if options.nnue else None
        # Only cache history-independent static scores and move hints. Terminal
        # scores and alpha-beta bounds depend on the path to this position.
        self.scores = {}
        self.hints = {}

    def static(self, board: chess.Board) -> int:
        if not self.options.transposition_table:
            return evaluate(board, self.options, self.accumulator)
        key = _key(board)
        if key not in self.scores:
            if len(self.scores) >= TABLE_LIMIT:
                self.scores.clear()
            self.scores[key] = evaluate(board, self.options, self.accumulator)
        return self.scores[key]

    def negamax(self, board: chess.Board, depth: int, alpha: int, beta: int,
                ply: int, remaining: int) -> int:
        if self.should_stop is not None and self.should_stop():
            raise _SearchInterrupted
        if not board.legal_moves:
            return -MATE_SCORE + ply if board.is_check() else 0
        if board.is_insufficient_material() or board.is_seventyfive_moves() or board.is_fivefold_repetition():
            return 0
        if depth == 0 and remaining == 0:
            return self.static(board)

        # In check all evasions are mandatory candidates. Otherwise we may
        # stop at the current score or explore a capture or promotion.
        tactical_only = depth == 0 and not board.is_check()
        best = self.static(board) if tactical_only else -INFINITY
        if self.options.alpha_beta:
            if best >= beta:
                return best
            alpha = max(alpha, best)
        key = _key(board) if self.options.transposition_table else None
        moves = _ordered_moves(board, self.options, self.hints.get(key), tactical_only)
        best_move = None
        for move in moves:
            board.push(move)
            try:
                score = -self.negamax(board, max(depth - 1, 0), -beta, -alpha,
                                      ply + 1, remaining - int(depth == 0))
            finally:
                board.pop()
            if score > best:
                best, best_move = score, move
            if self.options.alpha_beta:
                alpha = max(alpha, best)
                if alpha >= beta:
                    break
        if key is not None and best_move is not None:
            if len(self.hints) >= TABLE_LIMIT:
                self.hints.clear()
            self.hints[key] = best_move
        return best


def find_best_move(board: chess.Board, depth: int, *,
                   should_stop: Callable[[], bool] | None = None,
                   options: Features = ORIGINAL) -> chess.Move | None:
    """Keep the last completed iteration, or a legal fallback if interrupted."""
    if depth < 1:
        raise ValueError("Search depth must be at least 1.")
    position = board.copy()
    if position.outcome() is not None:
        return None

    search = _Search(options, should_stop)
    extension = QUIET_DEPTH if options.quiescence else 0
    best_move = None
    start = 1 if options.iterative_deepening else depth
    for current in range(start, depth + 1):
        moves = _ordered_moves(position, options, best_move)
        candidate = moves[0]
        best_score = -INFINITY
        for move in moves:
            position.push(move)
            try:
                beta = -best_score if options.alpha_beta else INFINITY
                score = -search.negamax(position, current - 1, -INFINITY, beta, 1, extension)
            except _SearchInterrupted:
                return best_move or candidate
            finally:
                position.pop()
            if score > best_score:
                best_score, candidate = score, move
        best_move = candidate
    return best_move
