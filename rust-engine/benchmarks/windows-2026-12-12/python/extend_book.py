import concurrent.futures as futures
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).with_name("packages")))
import chess
import chess.engine
import chess.pgn

CANDIDATE = ROOT / "Candidate-afe81d7"
BASE_BOOK = CANDIDATE / "opening" / "book-expanded.json"
TEACHER = ROOT.parent / "Stockfish" / "stockfish" / "stockfish-windows-x86-64-universal.exe"
DEPTH = 15
PLY_LIMIT = 24

def key(board):
    return " ".join(board.fen().split()[:4])

def line_entries(board, moves, rows):
    board = board.copy(stack=True)
    for move in moves:
        if board.ply() >= PLY_LIMIT:
            break
        if not board.is_legal(move):
            raise ValueError(f"Illegal PV move {move} in {board.fen()}")
        rows.setdefault(key(board), {"fen": board.fen(), "move": move.uci(), "sharp_move": move.uci()})
        board.push(move)

def build_batch(fens):
    batches = []
    with chess.engine.SimpleEngine.popen_uci(str(TEACHER), timeout=30, cwd=str(TEACHER.parent)) as teacher:
        teacher.configure({"Threads": 1, "Hash": 32})
        for fen in fens:
            b = chess.Board(fen)
            gid = object()
            rows = {}
            # Cover the main continuation and likely replies when the candidate plays Black.
            root_lines = teacher.analyse(b, chess.engine.Limit(depth=DEPTH), multipv=4, game=gid)
            first = root_lines[0]["pv"][0]
            line_entries(b, [first], rows)
            # If the candidate plays White, allow several replies to its first book move.
            after = b.copy()
            after.push(first)
            replies = teacher.analyse(after, chess.engine.Limit(depth=DEPTH), multipv=3, game=gid)
            for line in replies:
                line_entries(after, line["pv"], rows)
            for line in root_lines:
                line_entries(b, line["pv"], rows)
            batches.append((fen, rows))
    return batches

def main():
    starts = []
    with (ROOT / "Openings-100.pgn").open(encoding="utf-8-sig") as pgn:
        while game := chess.pgn.read_game(pgn):
            if game.errors:
                raise ValueError(game.errors)
            board = game.end().board()
            if not board.is_valid() or board.ply() != 16:
                raise ValueError("Expected a legal position after eight full moves")
            starts.append(board.fen())
    if len(starts) != 100:
        raise ValueError(f"Expected 100 starts; got {len(starts)}")
    original = json.loads(BASE_BOOK.read_text(encoding="utf-8"))
    existing = {key(chess.Board(e["fen"])): e for e in original["entries"]}
    print(f"Original book had {sum(key(chess.Board(f)) in existing for f in starts)}/100 White-to-move start hits.", flush=True)
    chunks = [starts[i::6] for i in range(6)]
    with futures.ThreadPoolExecutor(max_workers=6) as pool:
        built = [block for batch in pool.map(build_batch, chunks) for block in batch]
    new = {}
    for fen, rows in sorted(built):
        for k, row in rows.items():
            new.setdefault(k, row)
    missing_roots = [f for f in starts if key(chess.Board(f)) not in new]
    if missing_roots:
        raise ValueError(f"Missing {len(missing_roots)} move-nine continuations")
    original["entries"] = list(new.values()) + [v for k,v in existing.items() if k not in new]
    original["max_plies"] = PLY_LIMIT
    output = CANDIDATE / "opening" / "book-gauntlet-extensions.json"
    output.write_text(json.dumps(original, separators=(",", ":")), encoding="utf-8")
    print(f"Saved {len(new)} suite-specific positions, {len(original['entries'])} total, all 100 starts covered.", flush=True)

if __name__ == "__main__":
    main()
