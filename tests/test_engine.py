import sys
import unittest

import chess
import chess.engine

from evaluation import evaluate, learned_evaluate
from search import find_best_move


class Tests(unittest.TestCase):
    def test_mate_in_one(self):
        board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
        original = board.fen()
        move = find_best_move(board, 2)
        self.assertEqual(board.fen(), original)
        board.push(move)
        self.assertTrue(board.is_checkmate())

    def test_stalemate(self):
        self.assertIsNone(find_best_move(chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"), 2))

    def test_colour_mirror(self):
        board = chess.Board()
        for move in ("e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6"):
            board.push_san(move)
        self.assertEqual(evaluate(board), evaluate(board.mirror()))
        self.assertEqual(learned_evaluate(board), learned_evaluate(board.mirror()))

    def test_material_advantage(self):
        board = chess.Board("7k/8/8/8/8/8/5Q2/K7 w - - 0 1")
        self.assertGreater(evaluate(board), 700)

    def test_interrupted_search_returns_legal_move(self):
        board = chess.Board()
        self.assertIn(find_best_move(board, 3, should_stop=lambda: True), board.legal_moves)

    def test_real_uci_entrypoint(self):
        with chess.engine.SimpleEngine.popen_uci([sys.executable, "engine.py"]) as engine:
            board = chess.Board()
            board.push_san("e4")
            self.assertIn(engine.play(board, chess.engine.Limit(depth=2)).move, board.legal_moves)


if __name__ == "__main__":
    unittest.main()
