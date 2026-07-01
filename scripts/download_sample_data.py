"""Re-fetch the bundled Telco customer churn sample if it ever goes missing.

Usage:
    python scripts/download_sample_data.py
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

# Local repo paths (scripts/ is one level deep).
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "sample" / "telco_churn.csv"
OUT.parent.mkdir(parents=True, exist_ok=True)

CANDIDATES = [
    "https://raw.githubusercontent.com/treselle-systems/customer_churn_analysis/master/WA_Fn-UseC_-Telco-Customer-Churn.csv",
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-EDA/main/Telco_customer_churn.csv",
]


def main() -> int:
    if OUT.exists() and OUT.stat().st_size > 100_000:
        print(f"Already present: {OUT} ({OUT.stat().st_size // 1024} KB)")
        return 0

    for url in CANDIDATES:
        print(f"Trying {url}…")
        try:
            with urllib.request.urlopen(url, timeout=20) as resp:
                data = resp.read()
            if len(data) < 100_000:
                print(f"  Too small ({len(data)} bytes), trying next.")
                continue
            OUT.write_bytes(data)
            print(f"  OK — wrote {len(data) // 1024} KB to {OUT}")
            return 0
        except Exception as e:
            print(f"  Failed: {e}")
    print("All candidates failed.")
    return 1


if __name__ == "__main__":
    sys.exit(main())