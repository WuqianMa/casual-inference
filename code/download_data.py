"""
Download state-year crime panel.

Source: CORGIS State Crime dataset
https://corgis-edu.github.io/corgis/csv/state_crime/

A single CSV from the FBI Uniform Crime Reports, covering all 50 states + DC,
1960-2019, with both counts and per-100,000 rates for all standard crime
categories. The CORGIS project mirrors the FBI's annual "Crime in the United
States" publications.

Output:
    raw/state_crime_panel.csv     -- state-year long panel with cleaned column
                                     names ready for clean_data.py.

Usage:
    python3 download_data.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
import urllib.request
import time

import pandas as pd

URL = "https://corgis-edu.github.io/corgis/datasets/csv/state_crime/state_crime.csv"

NAME_TO_ABBR = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR",
    "California": "CA", "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE",
    "District of Columbia": "DC", "Florida": "FL", "Georgia": "GA", "Hawaii": "HI",
    "Idaho": "ID", "Illinois": "IL", "Indiana": "IN", "Iowa": "IA",
    "Kansas": "KS", "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME",
    "Maryland": "MD", "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN",
    "Mississippi": "MS", "Missouri": "MO", "Montana": "MT", "Nebraska": "NE",
    "Nevada": "NV", "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM",
    "New York": "NY", "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH",
    "Oklahoma": "OK", "Oregon": "OR", "Pennsylvania": "PA", "Rhode Island": "RI",
    "South Carolina": "SC", "South Dakota": "SD", "Tennessee": "TN", "Texas": "TX",
    "Utah": "UT", "Vermont": "VT", "Virginia": "VA", "Washington": "WA",
    "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY",
}

# Map CORGIS column names -> our canonical names.
RENAME = {
    "State": "state_name",
    "Year": "year",
    "Data.Population": "population",
    "Data.Rates.Property.All": "property_rate",
    "Data.Rates.Property.Burglary": "burglary_rate",
    "Data.Rates.Property.Larceny": "theft_rate",
    "Data.Rates.Property.Motor": "vehicle_theft_rate",
    "Data.Rates.Violent.All": "violent_rate",
    "Data.Rates.Violent.Assault": "assault_rate",
    "Data.Rates.Violent.Murder": "murder_rate",
    "Data.Rates.Violent.Rape": "rape_rate",
    "Data.Rates.Violent.Robbery": "robbery_rate",
    "Data.Totals.Property.All": "property_count",
    "Data.Totals.Property.Burglary": "burglary_count",
    "Data.Totals.Property.Larceny": "theft_count",
    "Data.Totals.Property.Motor": "vehicle_theft_count",
    "Data.Totals.Violent.All": "violent_count",
    "Data.Totals.Violent.Assault": "assault_count",
    "Data.Totals.Violent.Murder": "murder_count",
    "Data.Totals.Violent.Rape": "rape_count",
    "Data.Totals.Violent.Robbery": "robbery_count",
}


def fetch_csv(url: str, *, retries: int = 3, timeout: int = 60) -> bytes:
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:
            last = e
            time.sleep(2.0 * (i + 1))
    raise RuntimeError(f"GET {url} failed: {last}")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
    project_root = Path(__file__).resolve().parent.parent
    data_raw = project_root / "data" / "raw"
    data_raw.mkdir(parents=True, exist_ok=True)
    out = data_raw / "state_crime_panel.csv"

    logging.info("Downloading %s", URL)
    blob = fetch_csv(URL)
    raw_csv = data_raw / "corgis_state_crime_raw.csv"
    raw_csv.write_bytes(blob)
    logging.info("Wrote raw bytes to %s (%d KB)", raw_csv, len(blob) // 1024)

    df = pd.read_csv(raw_csv)
    df = df.rename(columns=RENAME)

    # Drop the "United States" aggregate row; we want state-level panel only.
    df = df[df["state_name"] != "United States"].copy()
    df["state"] = df["state_name"].map(NAME_TO_ABBR)
    if df["state"].isna().any():
        missing = df.loc[df["state"].isna(), "state_name"].unique().tolist()
        raise RuntimeError(f"Unmapped state names: {missing}")

    cols = (["state", "state_name", "year", "population"]
            + [c for c in df.columns
               if c.endswith(("_rate", "_count"))])
    df = df[cols].sort_values(["state", "year"]).reset_index(drop=True)

    df.to_csv(out, index=False)
    logging.info("Wrote %s: %d rows, %d states, years %d-%d",
                 out, len(df), df["state"].nunique(),
                 df["year"].min(), df["year"].max())
    return 0


if __name__ == "__main__":
    sys.exit(main())
