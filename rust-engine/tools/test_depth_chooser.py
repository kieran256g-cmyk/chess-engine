"""Drive the depth selector through UCI and the interactive entry point."""
import pathlib
import subprocess

import chess
import chess.engine

ROOT = pathlib.Path(__file__).resolve().parents[1]
ENGINE = ROOT / "target" / "release" / "kieran-chess"
FEN = "r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1"


def main():
    config = ["--config", str(ROOT / "config.json")]
    b = chess.Board(FEN)
    with chess.engine.SimpleEngine.popen_uci([str(ENGINE), *config, "--depth", "3"], cwd=ROOT) as eng:
        assert "Search Depth" in eng.options
        r = eng.play(b, chess.engine.Limit(), info=chess.engine.INFO_ALL)
        assert r.info["depth"] == 3 and "time" in r.info and r.move in b.legal_moves
        eng.configure({"Search Depth": 4})
        assert eng.play(b, chess.engine.Limit(), info=chess.engine.INFO_ALL).info["depth"] == 4
        assert eng.play(b, chess.engine.Limit(depth=2), info=chess.engine.INFO_ALL).info["depth"] == 2
        eng.configure({"Search Depth": 0})
        r = eng.play(b, chess.engine.Limit(time=.008), info=chess.engine.INFO_ALL)
        assert r.move in b.legal_moves
    r = subprocess.run([str(ENGINE), *config, "--depth", "3", "--play"], cwd=ROOT,
                       input="depths\ndepth next\ndepth 33\nquit\n", text=True,
                       capture_output=True, check=True, timeout=5).stdout
    assert "Tested depth tiers: 1, 2, 3, 5, 6, 7" in r and "Depth 5:" in r
    assert "depth must be an integer" in r
    print("Verified CLI depth, in-game tiers, UCI override, and time reporting.")


if __name__ == "__main__":
    main()
