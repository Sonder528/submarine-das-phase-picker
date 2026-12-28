"""Redraw saved results. Run python redraw.py for all figures or pass figure numbers."""

import sys
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
MODULES = {
    "1": "fields",
    "2": "network",
    "3": "interval",
    "4": "summary",
    "5": "fields",
    "S1": "extra",
    "S2": "extra",
}


def main(numbers=None):
    if not __debug__:
        raise SystemExit("Run without -O to enable numerical checks.")
    for name in numbers or MODULES:
        key = str(name).upper().removeprefix("FIG")
        if key not in MODULES:
            raise SystemExit(f"Select from 1–5, S1 and S2. Unknown figure {name!r}.")
        module = import_module(MODULES[key])
        from style import BASE, mpl

        with mpl.rc_context(BASE):
            getattr(module, "fig" + key)()


if __name__ == "__main__":
    main(sys.argv[1:])
