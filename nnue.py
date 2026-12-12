"""Small incremental neural correction shared with the Rust engine."""

from functools import cache
import json
from pathlib import Path

import chess

MODEL_PATH = Path(__file__).with_name("nnue.json")
SCALE = 1024
HIDDEN = 16


@cache
def _model():
    return json.loads(MODEL_PATH.read_text(encoding="utf-8"))


class Accumulator:
    """One per search. Update only changed piece-square inputs between evaluations."""

    def __init__(self):
        self.previous = [0] * 12
        self.hidden = [0] * HIDDEN
        self.model = _model()

    def score(self, board: chess.Board) -> int:
        weights = self.model["weights"]
        for color in chess.COLORS:
            sign = 1 if color else -1
            for piece in chess.PIECE_TYPES:
                index = (0 if color else 6) + piece - 1
                mask = board.pieces_mask(piece, color)
                changed = self.previous[index] ^ mask
                self.previous[index] = mask
                for square in chess.scan_forward(changed):
                    direction = sign if mask & chess.BB_SQUARES[square] else -sign
                    oriented = square if color else chess.square_mirror(square)
                    row = weights[(piece - 1) * 64 + oriented]
                    for i, weight in enumerate(row):
                        self.hidden[i] += direction * weight

        # Odd activation preserves colour symmetry. Integer updates avoid drift.
        output = sum(
            max(-SCALE, min(SCALE, value)) * coefficient
            for value, coefficient in zip(self.hidden, self.model["output"])
        )
        white = round(output / (SCALE * SCALE))
        return white if board.turn else -white
