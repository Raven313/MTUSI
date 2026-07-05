from __future__ import annotations
import argparse
import pandas as pd
from pathlib import Path
from src.common.io import read_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comparison", "--input", dest="comparison", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    data = read_json(args.comparison)
    df = pd.DataFrame(data.get("models", []))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="comparison")
    print(f"Excel report written to {out}")

if __name__ == "__main__":
    main()
