"""Switches shared by terminal play, UCI and the search API."""

import json
from dataclasses import dataclass, fields, replace
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).with_name("features.json")


@dataclass(frozen=True)
class Features:
    # Defaults preserve the original Python API and provide a comparison preset.
    material: bool = True
    center_control: bool = True
    piece_square_tables: bool = False
    tapered_evaluation: bool = False
    mobility: bool = False
    bishop_pair: bool = False
    doubled_pawns: bool = False
    isolated_pawns: bool = False
    passed_pawns: bool = False
    king_safety: bool = False
    open_file_rooks: bool = False
    knight_outposts: bool = False

    alpha_beta: bool = True
    capture_ordering: bool = True
    promotion_ordering: bool = True
    move_ordering: bool = False
    quiescence: bool = False
    transposition_table: bool = False
    iterative_deepening: bool = False

    tuned_weights: bool = False
    nnue: bool = False

    @classmethod
    def load(cls, path: Path = DEFAULT_CONFIG) -> "Features":
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object of feature groups.")
        switches = {}
        for group, options in data.items():
            if group not in ("evaluation", "search", "learning") or not isinstance(options, dict):
                raise ValueError(f"Invalid feature group: {group}")
            for name, enabled in options.items():
                if name not in LABELS or name in switches or type(enabled) is not bool:
                    raise ValueError(f"Invalid or repeated switch: {name} (use true or false)")
                switches[name] = enabled
        return cls(**switches)

    def set_option(self, args: list[str]) -> "Features":
        words = [word.lower() for word in args]
        if len(words) < 4 or words[0] != "name" or words[-2] != "value":
            raise ValueError("Expected setoption name <feature> value true/false")
        name = "_".join(words[1:-2])
        if name not in LABELS or words[-1] not in ("true", "false", "on", "off"):
            raise ValueError("Unknown switch or invalid value")
        return replace(self, **{name: words[-1] in ("true", "on")})


LABELS = {f.name: f.name.replace("_", " ").title() for f in fields(Features)}
LABELS["nnue"] = "NNUE"
ORIGINAL = Features()
