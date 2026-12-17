"""Fetch live mutual fund NAV history from mfapi.in and save as raw CSV files."""

from pathlib import Path
import time
import pandas as pd
import requests

RAW_DIR = Path(__file__).resolve().parent / "data" / "raw"
API_BASE_URL = "https://api.mfapi.in/mf"

SCHEMES: dict[int, str] = {
    125497: "hdfc_top_100_direct",
    119551: "sbi_bluechip",
    120503: "icici_bluechip",
    118632: "nippon_large_cap",
    119092: "axis_bluechip",
    120841: "kotak_bluechip",
}


def fetch_scheme_nav(scheme_code: int, timeout: int = 30) -> tuple[dict, pd.DataFrame]:
    """Fetch and parse JSON NAV data for a single AMFI scheme code from mfapi.in."""
    url = f"{API_BASE_URL}/{scheme_code}"
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    payload = response.json()

    if payload.get("status") != "SUCCESS" or not payload.get("data"):
        raise ValueError(f"Unexpected API response for scheme {scheme_code}: {payload.get('status')}")

    meta = payload.get("meta", {})
    df = pd.DataFrame(payload["data"])
    df["amfi_code"] = int(meta.get("scheme_code", scheme_code))
    df["scheme_name"] = meta.get("scheme_name", "")
    df["fund_house"] = meta.get("fund_house", "")
    df["scheme_category"] = meta.get("scheme_category", "")
    df["scheme_type"] = meta.get("scheme_type", "")
    df["nav"] = pd.to_numeric(df["nav"], errors="coerce")
    df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y", errors="coerce").dt.strftime("%Y-%m-%d")

    ordered_cols = [
        "amfi_code",
        "scheme_name",
        "fund_house",
        "scheme_category",
        "scheme_type",
        "date",
        "nav",
    ]
    df = df[ordered_cols].sort_values("date").reset_index(drop=True)
    return meta, df


def main() -> None:
    """Fetch live NAVs for HDFC Top 100 Direct and 5 key Large Cap schemes."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    for idx, (code, slug) in enumerate(SCHEMES.items()):
        if idx > 0:
            time.sleep(0.5)
        meta, df = fetch_scheme_nav(code)
        out_path = RAW_DIR / f"live_nav_{code}_{slug}.csv"
        df.to_csv(out_path, index=False)
        print(
            f"[{code}] {meta.get('scheme_name')} | rows={len(df)} | "
            f"date_range={df['date'].min()} to {df['date'].max()} | saved -> {out_path.name}"
        )


if __name__ == "__main__":
    main()
