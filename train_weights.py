"""Send the existing compressed teacher labels to the native Rust trainer."""

import argparse
import gzip
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
RUST = ROOT / "rust-engine"
DATA = RUST / "teacher-results"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, help="Use an already built Rust engine")
    parser.add_argument("--output", type=Path, default=ROOT, help="Directory for both weight files")
    args = parser.parse_args()
    binary = args.binary
    if binary is None:
        subprocess.run(["cargo", "build", "--release", "--locked"], cwd=RUST, check=True)
        binary = RUST / "target/release" / ("kieran-chess.exe" if sys.platform == "win32" else "kieran-chess")
    datasets = {}
    for name in ("training", "validation"):
        with gzip.open(DATA / f"{name}-labelled.json.gz") as stream:
            datasets[name] = json.load(stream)["rows"]
    run = subprocess.run([binary.resolve(), "--fit-weights"], input=json.dumps(datasets).encode(),
                         stdout=subprocess.PIPE, check=True)
    result = json.loads(run.stdout)
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as tmp:
        weights = Path(tmp) / "tuned_weights.json"
        network = Path(tmp) / "nnue.json"
        weights.write_text(json.dumps(result["weights"], indent=2) + "\n", encoding="utf-8")
        rows = ",\n".join("    " + json.dumps(row) for row in result["network"]["weights"])
        network.write_text(
            '{\n  "weights": [\n' + rows + '\n  ],\n  "output": '
            + json.dumps(result["network"]["output"]) + '\n}\n', encoding="utf-8",
        )
        for path in (weights, network):
            path.replace(args.output / path.name)
    for name, error in zip(("Handcrafted", "Tuned", "Tuned + NNUE"), result["mae"]):
        print(f"{name} on {result['validation']} validation boards: {error:.2f} cp MAE")


if __name__ == "__main__":
    main()
