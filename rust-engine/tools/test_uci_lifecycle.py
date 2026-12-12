"""An interrupted game must not affect a later fixed-depth search."""
from pathlib import Path
import subprocess

import chess

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "target" / "release" / "kieran-chess"
FEN = "r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1"


def query(reuse):
    cmd = [str(BINARY), "--config", str(ROOT / "config.json")]
    with subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True) as engine:
        def send(s):
            engine.stdin.write(s+"\n")
            engine.stdin.flush()

        def collect():
            last = None
            while True:
                line = engine.stdout.readline()
                if not line:
                    raise RuntimeError("Unexpected EOF before bestmove")
                if line.startswith("info depth "):
                    seq = line.split()
                    last = (seq[2], seq[4:6], seq[7] if "nodes" in seq else None)
                if line.startswith("bestmove "):
                    return line.split()[1], last

        if reuse:
            send("position startpos")
            send("go infinite")
            while True:
                line = engine.stdout.readline()
                if not line or line.startswith("bestmove "):
                    raise RuntimeError("Expected the first search to be active")
                if line.startswith("info depth "):
                    break
            send("stop")
            first, _ = collect()
            assert chess.Move.from_uci(first) in chess.Board().legal_moves
            send("ucinewgame")
        send(f"position fen {FEN}")
        send("go depth 4")
        move, counters = collect()
        assert chess.Move.from_uci(move) in chess.Board(FEN).legal_moves
        send("quit")
        assert "bestmove" not in engine.stdout.read()
        return move, counters


if __name__ == "__main__":
    assert query(True) == query(False)
    print("Interrupted search followed by a new game matched a fresh engine.")
