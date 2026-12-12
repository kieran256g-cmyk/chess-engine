"""Regression checks for switch isolation, search and incremental evaluation."""

from dataclasses import replace
import unittest

import chess

from evaluation import breakdown, evaluate
from features import Features, LABELS, ORIGINAL
from nnue import Accumulator
from search import find_best_move


class FeatureTests(unittest.TestCase):
    def test_original_and_live_switches(self):
        board = chess.Board()
        board.push_san("e4")
        self.assertEqual(evaluate(board), -12)
        self.assertEqual(evaluate(board, replace(ORIGINAL, center_control=False)), 0)
        options = Features.load()
        for name, label in LABELS.items():
            before = getattr(options, name)
            updated = options.set_option(["name", *label.split(), "value", str(not before)])
            self.assertEqual(updated, replace(options, **{name: not before}))
        with self.assertRaises(ValueError):
            options.set_option(["name", "Material", "value", "maybe"])

    def test_scores_are_independent_and_color_symmetric(self):
        options = replace(Features.load(), nnue=True, tuned_weights=True)
        board = chess.Board("r3k2r/pp3p2/4b1p1/3N4/2P5/2P5/4BP1P/R3KB2 w Qkq - 0 1")
        scores = breakdown(board, options)
        self.assertEqual(scores, breakdown(board.mirror(), options))
        for term in scores:
            remaining = breakdown(board, replace(options, **{term: False}))
            self.assertEqual(remaining, {k: v for k, v in scores.items() if k != term})
        self.assertEqual(evaluate(board, Features(**dict.fromkeys(LABELS, False))), 0)

    def test_outpost_and_pawn_structure(self):
        options = Features.load()
        board = chess.Board("4k3/8/8/3N4/2P5/2P5/8/4K3 w - - 0 1")
        scores = breakdown(board, options)
        self.assertEqual(scores["knight_outposts"], 25)
        self.assertEqual(scores["doubled_pawns"], -15)
        self.assertEqual(scores["isolated_pawns"], -24)
        self.assertGreater(scores["passed_pawns"], 0)
        board.set_piece_at(chess.E7, chess.Piece(chess.PAWN, chess.BLACK))
        self.assertEqual(breakdown(board, options)["knight_outposts"], 0)

    def test_accumulator_survives_special_moves_and_undo(self):
        state = Accumulator()
        for fen, move in [
            ("r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1", "e5d6"),
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1"),
            ("4k2r/6P1/8/8/8/8/8/4K3 w - - 0 1", "g7h8q"),
        ]:
            board = chess.Board(fen)
            original = state.score(board)
            board.push_uci(move)
            self.assertEqual(state.score(board), Accumulator().score(board))
            board.pop()
            self.assertEqual(state.score(board), original)

    def test_recapture_beyond_horizon(self):
        board = chess.Board("3q2k1/3r4/8/8/8/8/8/3Q2K1 w - - 0 1")
        trap = chess.Move.from_uci("d1d7")
        self.assertEqual(find_best_move(board, 1), trap)
        for pruning in (False, True):
            options = Features(quiescence=True, alpha_beta=pruning, transposition_table=True)
            self.assertNotEqual(find_best_move(board, 1, options=options), trap)
        self.assertEqual(board.move_stack, [])

    def test_mate_and_stop_with_switches_disabled(self):
        board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
        disabled = Features(**dict.fromkeys(LABELS, False))
        move = find_best_move(board, 1, options=disabled)
        board.push(move)
        self.assertTrue(board.is_checkmate())
        self.assertIsNone(find_best_move(board, 1, options=disabled))
        board.pop()
        stopped = find_best_move(board, 4, options=Features.load(), should_stop=lambda: True)
        self.assertIn(stopped, board.legal_moves)
        self.assertFalse(board.move_stack)


if __name__ == "__main__":
    unittest.main()
