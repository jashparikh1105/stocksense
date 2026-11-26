"""Headless smoke test: drive every page of the real app (via app.py navigation)
on both demo datasets and fail on any exception.

    python scripts/smoke_test_pages.py
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

from stocksense.synth import generate_dataset  # noqa: E402

PAGES = ["views/home.py", "views/data.py", "views/forecast.py", "views/policy.py", "views/optimizer.py",
         "views/whatif.py", "views/orders.py", "views/methodology.py"]


def run(profile: str) -> int:
    sales, products = generate_dataset(profile)
    failures = 0
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=240)
    at.session_state["sales"] = sales
    at.session_state["products"] = products
    at.session_state["dataset_name"] = f"Demo: {profile}"
    at.run()
    for page in PAGES:
        t = time.time()
        at.switch_page(page).run()
        errs = [e.value for e in at.exception]
        print(f"[{profile}] {page:24s} {time.time() - t:5.1f}s  {'FAIL ' + str(errs[:1]) if errs else 'ok'}")
        failures += bool(errs)
        if page.endswith("optimizer.py") and not errs:
            submit = [b for b in at.button if "Optimize" in str(b.label)]
            if submit:
                submit[0].click().run()
                errs = [e.value for e in at.exception]
                print(f"   optimizer submit: {'FAIL ' + str(errs[:1]) if errs else 'ok'} "
                      f"{[f'{m.label}={m.value}' for m in at.metric][-4:]}")
                failures += bool(errs)
        if page.endswith("whatif.py") and not errs:
            btn = [b for b in at.button if "Run portfolio" in str(b.label)]
            if btn:
                btn[0].click().run()
                errs = [e.value for e in at.exception]
                print(f"   portfolio sim: {'FAIL ' + str(errs[:1]) if errs else 'ok'}")
                failures += bool(errs)
            btn = [b for b in at.button if "reorder point that survives" in str(b.label)]
            if btn:
                btn[0].click().run()
                errs = [e.value for e in at.exception]
                print(f"   stress test: {'FAIL ' + str(errs[:1]) if errs else 'ok'}")
                failures += bool(errs)
    return failures


if __name__ == "__main__":
    total = sum(run(p) for p in ("electrical", "retail"))
    print("ALL PAGES OK" if total == 0 else f"{total} FAILURES")
    sys.exit(1 if total else 0)
