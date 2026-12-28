"""Draw Figure 2a alone, or export each panel separately with --details."""

import argparse
import os
from pathlib import Path

from redraw import ROOT

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--details",
        action="store_true",
        help="Export the three panels and a combined mechanism diagram.",
    )
    details = parser.parse_args().details
    target = "figures_zh" if os.environ.get("FIG_LANG", "en").lower() == "zh" else "figures"
    root = Path(os.getenv("PLOT_OUTPUT", ROOT / target))
    if not details:
        root = root / "Fig2a"
    elif "PLOT_OUTPUT" not in os.environ:
        root = root / "Fig2_panels"
    os.environ["PLOT_OUTPUT"] = str(root)
    from network import architecture, interval_detail, sampling_detail
    from style import BASE, Figure, mpl

    with mpl.rc_context(BASE):
        page = Figure("2a")
        architecture(page)
        page.save()
        if details:
            middle = Figure("2b", area=(0, 198, 518.4, 190))
            sampling_detail(middle)
            middle.save()
            lower = Figure("2c", area=(0, 398, 518.4, 126.88))
            interval_detail(lower)
            lower.save()

            mechanisms = Figure("2bc", area=(0, 198, 518.4, 326.88))
            sampling_detail(mechanisms)
            interval_detail(mechanisms)
            mechanisms.save()
