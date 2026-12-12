"""Run the Rust self-play fitter on a compressed game archive."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import chess

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "target/release" / ("kieran-chess.exe" if sys.platform == "win32" else "kieran-chess")

# The separate teacher experiments still import these feature helpers.
N, EXTRA = 385, 10
PHASE = (0, 1, 1, 2, 4, 0)
FEATURE_NAMES = ["isolated_pawns","doubled_pawns","passed_pawns","passed_progress_sq",
                 "supported_pawns","rook_semi_open","rook_open","king_shield",
                 "central_home_king","home_minors"]


def structure(board, color):
    import numpy as np

    own = board.pawns & board.occupied_co[color]
    enemy = board.pawns & board.occupied_co[not color]
    x = np.zeros(EXTRA)
    seen = 0
    for s in chess.scan_forward(own):
        f,r = s%8, s//8
        adj = (chess.BB_FILES[f-1] if f else 0) | (chess.BB_FILES[f+1] if f<7 else 0)
        x[0] += not (adj & own)
        x[1] += bool(seen & (1<<f))
        seen |= 1<<f
        forward = (chess.BB_ALL << (8*(r+1))) & chess.BB_ALL if color else (1<<(8*r))-1
        if not (enemy & forward & (adj|chess.BB_FILES[f])):
            x[2] += 1
            x[3] += max(0,(r if color else 7-r)-2)**2
        behind = r-1 if color else r+1
        if 0<=behind<8:
            x[4] += bool(own & adj & chess.BB_RANKS[behind])
    for s in board.pieces(chess.ROOK,color):
        file=chess.BB_FILES[s%8]
        if not (file&own):
            x[5]+=1
            x[6]+=not (file&enemy)
    k=board.king(color)
    f,r=k%8,k//8
    home=0 if color else 7
    ahead=r+1 if color else r-1
    if 0<=ahead<8:
        mask=(chess.BB_FILES[f-1] if f else 0)|chess.BB_FILES[f]|(chess.BB_FILES[f+1] if f<7 else 0)
        x[7]=(own & mask & chess.BB_RANKS[ahead]).bit_count()
    x[8]=r==home and f in (3,4)
    x[9]=((board.knights|board.bishops) & board.occupied_co[color] & chess.BB_RANKS[home]).bit_count()
    return x


def features(board):
    import numpy as np

    x=np.zeros(N+EXTRA)
    p = min(24,sum((len(board.pieces(piece,True))+len(board.pieces(piece,False)))*PHASE[piece-1]
                   for piece in chess.PIECE_TYPES))
    for color in (chess.WHITE,chess.BLACK):
        sign=1 if color else -1
        for piece in chess.PIECE_TYPES:
            for sq in board.pieces(piece,color):
                x[(piece-1)*64+(sq if color else sq^56)] += sign
        x[N-1] += sign * (len(board.pieces(chess.BISHOP,color))>=2)
    x[N:]=structure(board,True)-structure(board,False)
    return p,x


def fit_archive(binary, games, config, model):
    with gzip.open(games, "rb") as stream:
        result = subprocess.run(
            [binary, "--config", config, "--fit-selfplay"], input=stream.read(),
            stdout=subprocess.PIPE, check=True,
        )
    candidate = json.loads(result.stdout)
    with TemporaryDirectory(dir=model.parent) as tmp:
        staged = Path(tmp) / model.name
        staged.write_bytes(result.stdout)
        staged.replace(model)
    print(json.dumps(candidate["training"]), flush=True)
    return candidate["training"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("games", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--binary", type=Path, default=BINARY)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        config = Path(tmp) / "config.json"
        config.write_text(json.dumps({"position_model": str(args.parent.resolve())}), encoding="utf-8")
        fit_archive(args.binary, args.games, config, args.model)


if __name__ == "__main__":
    main()
