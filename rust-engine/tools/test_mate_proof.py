"""Test the release binary through its UCI interface (no Stockfish needed)."""
import json
import pathlib
import subprocess
import re
import time
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
ENGINE = ROOT / "target" / "release" / "kieran-chess"
QUIET = "8/8/8/8/4K3/7k/Q7/8 w - - 0 1"
MATE1 = "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1"


def run(position, command, stop_after=None, config="mate-proof.json"):
    with subprocess.Popen([str(ENGINE), "--config", config], cwd=ROOT,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as engine:
        engine.stdin.write("isready\n")
        engine.stdin.flush()
        assert engine.stdout.readline().strip() == "readyok"
        start = time.monotonic()
        engine.stdin.write(f"position {position}\n{command}\n")
        engine.stdin.flush()
        if stop_after is not None:
            time.sleep(stop_after)
            engine.stdin.write("stop\n")
            engine.stdin.flush()
        lines = []
        while not any(line.startswith("bestmove ") for line in lines):
            line = engine.stdout.readline()
            if not line:
                raise RuntimeError("Engine quit before bestmove")
            lines.append(line.rstrip())
        elapsed = time.monotonic() - start
        engine.stdin.write("quit\n")
        engine.stdin.flush()
    return "\n".join(lines), elapsed


if __name__ == "__main__":
    lines, elapsed = run("fen " + QUIET, "go mate")
    assert "score mate 2" in lines and "bestmove e4f4" in lines, lines
    print(f"Quiet mate in two proven in {elapsed:.3f}s")
    lines, elapsed = run("fen " + MATE1, "go")
    assert "info string forced mate proven" in lines and "score mate 1" in lines, lines
    print(f"Automatic mate verification in {elapsed:.3f}s")
    # Depth one alone picks Rg1; the automatic solver instead finds Kd7.
    with tempfile.TemporaryDirectory() as tmp:
        config = json.loads((ROOT / "mate-proof.json").read_text())
        for key in ("position_model", "opening_book", "mate_detector"):
            config[key] = str(ROOT / config[key])
        config["depth"] = 1
        config["mate_time_ms"] = 200
        profile = pathlib.Path(tmp) / "proof-test.json"
        profile.write_text(json.dumps(config))
        fen = "8/8/1QK5/8/8/8/k7/2R5 w - - 0 1"
        lines, elapsed = run("fen " + fen, "go", config=profile)
        assert "info string forced mate proven" in lines and "score mate 2" in lines, lines
        assert "bestmove c6d7" in lines, lines
        print(f"Automatic depth extension found quiet Kd7 in {elapsed:.3f}s")
    lines, _ = run("fen " + QUIET, "go mate 1")
    assert "no forced mate proven" in lines, lines
    lines, _ = run("startpos", "go")
    assert "opening-book" in lines, lines
    base, _ = run("fen " + QUIET, "eval\ngo depth 1", config="classic-value.json")
    proof, _ = run("fen " + QUIET, "eval\ngo depth 1")
    assert re.sub(r" time \d+", "", base) == re.sub(r" time \d+", "", proof), (base, proof)
    lines, elapsed = run("startpos", "go mate", stop_after=0.10)
    assert "no forced mate proven" in lines and elapsed < 1, (lines, elapsed)
    print(f"Stopped mate proof in {elapsed:.3f}s")
    lines, elapsed = run("startpos", "go mate")
    assert "no forced mate proven" in lines and 4.8 < elapsed < 5.4, (lines, elapsed)
    print(f"Full-budget no-proof fallback in {elapsed:.3f}s")
    lines, elapsed = run("startpos", "go mate 99 movetime 80")
    assert "no forced mate proven" in lines and elapsed < 0.4, (lines, elapsed)
    print(f"Shorter UCI clock respected in {elapsed:.3f}s")
