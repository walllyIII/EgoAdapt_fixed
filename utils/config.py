"""
utils/config.py
Lightweight YAML config loader with command-line key=value overrides.
No external deps beyond PyYAML (included with most Python installs).
"""

import os
import copy
from typing import Any


# ── Try to import yaml; give helpful error if missing ─────────────────────
try:
    import yaml
except ImportError:
    raise ImportError("PyYAML is required: pip install pyyaml")


class DotDict(dict):
    """
    A dict subclass where keys are accessible as attributes.
    Supports nested access:  cfg.train.stage1.lr
    """

    def __getattr__(self, key):
        try:
            val = self[key]
        except KeyError:
            raise AttributeError(f"Config has no key '{key}'")
        return DotDict(val) if isinstance(val, dict) else val

    def __setattr__(self, key, value):
        self[key] = value

    def __delattr__(self, key):
        del self[key]

    def __repr__(self):
        lines = []
        self._repr_lines(lines, self, indent=0)
        return "\n".join(lines)

    @staticmethod
    def _repr_lines(lines, obj, indent):
        pad = "  " * indent
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, dict):
                    lines.append(f"{pad}{k}:")
                    DotDict._repr_lines(lines, v, indent + 1)
                else:
                    lines.append(f"{pad}{k}: {v}")
        else:
            lines.append(f"{pad}{obj}")


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base."""
    result = copy.deepcopy(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def _set_nested(d: dict, dotted_key: str, value: Any) -> None:
    """Set d[a][b][c] = value from dotted_key='a.b.c'."""
    keys = dotted_key.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    # Try to preserve numeric types
    raw = value
    for cast in (int, float):
        try:
            raw = cast(value)
            break
        except (ValueError, TypeError):
            pass
    if isinstance(raw, str) and raw.lower() in ("true", "false"):
        raw = raw.lower() == "true"
    if isinstance(raw, str) and raw.lower() == "null":
        raw = None
    d[keys[-1]] = raw


def load_config(cfg_path: str, overrides: list = None) -> DotDict:
    """
    Load a YAML config file and apply optional CLI overrides.

    Args:
        cfg_path  : path to .yaml file
        overrides : list of strings like ["train.stage1.lr=1e-3", "model.d=128"]

    Returns:
        DotDict (nested, attribute-accessible config)
    """
    # Force UTF-8: the YAML configs contain non-ASCII comment glyphs (box-drawing
    # rules), which break under a non-UTF-8 default locale (e.g. Windows GBK).
    with open(cfg_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    # Apply overrides
    for ov in (overrides or []):
        if "=" not in ov:
            raise ValueError(f"Override must be 'key=value', got: '{ov}'")
        key, val = ov.split("=", 1)
        _set_nested(raw, key.strip(), val.strip())

    return DotDict(raw)


def parse_args_and_config(argv=None):
    """
    Minimal CLI parser:
        --cfg  path/to/config.yaml   (required)
        key=value  ...               (optional overrides)

    Returns (cfg: DotDict, remaining_args: list)
    """
    import sys
    argv = argv if argv is not None else sys.argv[1:]

    cfg_path  = None
    overrides = []
    remaining = []

    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--cfg":
            i += 1
            cfg_path = argv[i]
        elif "=" in arg and not arg.startswith("-"):
            overrides.append(arg)
        else:
            remaining.append(arg)
        i += 1

    if cfg_path is None:
        cfg_path = os.path.join(
            os.path.dirname(__file__), "..", "configs", "default.yaml"
        )
        print(f"[config] No --cfg given, using default: {cfg_path}")

    cfg = load_config(cfg_path, overrides)
    return cfg, remaining
