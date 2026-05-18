"""
Build the analysis panel.

Inputs (paths relative to project root, one level above this script):
    data/raw/state_crime_panel.csv   -- output of download_data.py
    data/legalization_dates.csv      -- hand-coded recreational legalization dates

Output:
    data/analysis_panel.csv          -- state-year panel restricted to 2000-2019
                                        with treatment indicators and event time.

Identification choices documented in code:

  * Sample window: 2000-2019.
    - 2019 is the last year available from the source.
    - 2000 gives a long pre-period for visual parallel-trends checks while
      keeping the panel balanced (post-1995 the FBI reporting definitions
      and state coverage are stable).

  * Treatment: ``treat = 1`` if state has effective recreational legalization
    in or before year y, using ``rec_treat_year`` from legalization_dates.csv.
    ``rec_treat_year`` is the first FULL year of legalization (e.g. CO/WA
    legalized in December 2012 -> treat_year = 2013) so that the indicator
    cleanly maps to a year of exposure.

  * Never-treated controls: states whose rec_treat_year is missing OR after
    the end of the sample window. We exclude DC because it is not a state
    and its crime patterns are governed by federal policing.

  * The medical_legal_year column is kept for use as a time-varying control,
    addressing one of the main omitted-variable concerns.

The script also computes log outcomes and per-capita variables and stores
the panel as a tidy CSV ready for analysis.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

SAMPLE_START = 2000
SAMPLE_END = 2019


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"
    raw = pd.read_csv(data_dir / "raw" / "state_crime_panel.csv")
    legal = pd.read_csv(data_dir / "legalization_dates.csv")

    df = raw.merge(legal[["state", "rec_treat_year", "med_legal_year"]],
                   on="state", how="left")

    df = df[(df["year"] >= SAMPLE_START) & (df["year"] <= SAMPLE_END)].copy()

    # --- treatment indicators -------------------------------------------------
    in_window = df["rec_treat_year"].between(SAMPLE_START, SAMPLE_END)
    df["ever_treated"] = in_window.fillna(False).astype(int)
    df["treat"] = ((df["rec_treat_year"].notna())
                   & (df["year"] >= df["rec_treat_year"])).astype(int)
    df["event_time"] = np.where(df["rec_treat_year"].notna(),
                                df["year"] - df["rec_treat_year"],
                                np.nan)

    df["med_legal"] = ((df["med_legal_year"].notna())
                       & (df["year"] >= df["med_legal_year"])).astype(int)

    # --- outcome transformations ---------------------------------------------
    for col in ["violent_rate", "property_rate", "murder_rate", "burglary_rate",
                "theft_rate", "vehicle_theft_rate", "assault_rate", "robbery_rate"]:
        if col in df.columns:
            df[f"log_{col}"] = np.log(df[col].replace(0, np.nan))

    # Restrict to 50 states (drop DC) for a clean panel.
    df = df[df["state"] != "DC"].copy()

    # Drop any state-year rows missing the primary outcome (data integrity).
    df = df.dropna(subset=["violent_rate", "property_rate", "population"])

    out = data_dir / "analysis_panel.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    logging.info("Wrote %s: %d state-year rows, %d states, years %d-%d",
                 out, len(df), df["state"].nunique(),
                 df["year"].min(), df["year"].max())
    logging.info("Treated states in window: %s",
                 sorted(df.loc[df["ever_treated"] == 1, "state"].unique().tolist()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
