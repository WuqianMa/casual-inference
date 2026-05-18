"""
Pre-analysis for "Effect of state-level recreational marijuana legalization
on crime rates."

Inputs:
    data/analysis_panel.csv   (output of clean_data.py)

Outputs:
    figures/fig1_timing.png        -- treatment-timing chart
    figures/fig2_means.png         -- raw time series (treated vs never-treated)
    figures/fig3_event_study.png   -- event-study coefficients
    figures/fig4_log_outcomes.png  -- log violent + log property side-by-side
    tables/tab1_summary.tex        -- summary statistics (means by group)
    tables/tab2_twfe.tex           -- baseline TWFE regression table

This is the pre-analysis script for the proposal. The point is to
exhibit data quality and parallel-trends plausibility, not to publish
final causal estimates.
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIG = ROOT / "figures"
TAB = ROOT / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_panel() -> pd.DataFrame:
    df = pd.read_csv(DATA / "analysis_panel.csv")
    logging.info("Loaded panel: %d rows, %d states", len(df), df["state"].nunique())
    return df


def save_tex_table(latex: str, path: Path) -> None:
    path.write_text(latex)
    logging.info("Wrote %s", path)


# ---------------------------------------------------------------------------
# Figure 1: treatment-timing chart
# ---------------------------------------------------------------------------
def fig_timing(df: pd.DataFrame) -> None:
    treated = (df[df["ever_treated"] == 1]
               .groupby("state")["rec_treat_year"].first()
               .sort_values())
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    years = sorted(df["year"].unique())
    states = list(treated.index)
    for i, st in enumerate(states):
        ty = int(treated[st])
        ax.hlines(i, df["year"].min(), df["year"].max(), color="0.85", lw=1.2, zorder=1)
        ax.hlines(i, ty, df["year"].max(), color="C3", lw=4, zorder=2)
        ax.plot(ty, i, "o", color="C3", zorder=3)
        ax.text(df["year"].max() + 0.4, i, str(ty), va="center", fontsize=9, color="C3")
    ax.set_yticks(range(len(states)))
    ax.set_yticklabels(states)
    ax.set_xlim(df["year"].min() - 0.5, df["year"].max() + 2.5)
    ax.set_xlabel("Year")
    ax.set_title("Recreational marijuana legalization timing (first full year)\n"
                 "Treated states — red bars indicate post-treatment periods",
                 fontsize=11)
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIG / "fig1_timing.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: raw time series, treated vs never-treated means
# ---------------------------------------------------------------------------
def fig_means(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharex=True)
    for ax, ycol, title in zip(
        axes,
        ["violent_rate", "property_rate"],
        ["Violent crime rate (per 100k)", "Property crime rate (per 100k)"],
    ):
        g = (df.groupby(["year", "ever_treated"])[ycol]
             .mean().reset_index())
        for treated, marker, label, color in [
            (1, "o-", "Ever-treated states", "C3"),
            (0, "s-", "Never-treated states", "C0"),
        ]:
            sub = g[g["ever_treated"] == treated]
            ax.plot(sub["year"], sub[ycol], marker, label=label, lw=1.8, ms=4.5,
                    color=color)
        ax.axvspan(2013, 2019.5, color="grey", alpha=0.07, zorder=0)
        ax.axvline(2013, color="0.5", ls="--", lw=1)
        ax.set_title(title)
        ax.set_xlabel("Year")
        ax.legend(loc="lower left", fontsize=9, frameon=False)
        ax.set_xlim(2000, 2019)
        # annotate after legend so we can pick a corner that doesn't conflict
        ax.annotate("CO/WA legalize",
                    xy=(2013, ax.get_ylim()[1] * 0.96),
                    xytext=(2013.4, ax.get_ylim()[1] * 0.96),
                    fontsize=8.5, color="0.35", va="top", ha="left")
    axes[0].set_ylabel("Rate per 100,000")
    fig.suptitle("Mean crime rate over time, treated vs never-treated states",
                 fontsize=12.5, y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_means.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: event-study plot via OLS interactions
# ---------------------------------------------------------------------------
def fig_event_study(df: pd.DataFrame, outcome: str = "log_violent_rate") -> None:
    """
    Standard event-study: outcome on state FE + year FE + indicators for
    event time k (relative to treatment year), omitting k=-1 as baseline.

    We bin extreme leads/lags into endpoints {<= -5, >= +5} to keep the panel
    balanced. Standard errors clustered at the state level.
    """
    d = df.copy()
    # event time only defined for ever-treated states; never-treated take NaN
    # then we treat their k as "0" with an extra ever_treated interaction is
    # complicated; simpler: encode an explicit "never_treated" dummy and use
    # ever-treated × event-time interactions with k=-1 as omitted baseline.

    K_MIN, K_MAX = -5, 5
    d["k"] = d["event_time"]
    # bin extremes
    d.loc[d["k"] < K_MIN, "k"] = K_MIN
    d.loc[d["k"] > K_MAX, "k"] = K_MAX

    def k_label(v):
        if pd.isna(v):
            return "nt"
        k = int(v)
        return f"n{abs(k)}" if k < 0 else f"p{k}"

    d["k_str"] = np.where(d["ever_treated"] == 1, d["k"].map(k_label), "nt")

    # k_str values: "n5","n4",...,"n1","p0","p1",...,"p5","nt" (never-treated)
    # reference: "n1" (k=-1); absorbing baseline: "nt".
    dummies = pd.get_dummies(d["k_str"], prefix="k", prefix_sep="").astype(int)
    for c in ("kn1", "knt"):
        if c in dummies.columns:
            dummies = dummies.drop(columns=c)
    Xcols = list(dummies.columns)
    d = pd.concat([d, dummies], axis=1)

    formula = f"{outcome} ~ " + " + ".join(Xcols) + " + C(state) + C(year)"
    m = smf.ols(formula, data=d).fit(
        cov_type="cluster", cov_kwds={"groups": d["state"]}
    )

    def parse_k(label):  # "kn5" -> -5 ; "kp3" -> 3
        sign = -1 if label[1] == "n" else 1
        return sign * int(label[2:])

    ks_present = [parse_k(c) for c in Xcols]
    coefs = [m.params[c] for c in Xcols]
    ses = [m.bse[c] for c in Xcols]
    rows = sorted(zip(ks_present, coefs, ses), key=lambda x: x[0])

    # add reference k=-1 (zero by construction)
    ks_full, betas, lo, hi = [], [], [], []
    for k, b, se in rows:
        ks_full.append(k); betas.append(b); lo.append(b - 1.96 * se); hi.append(b + 1.96 * se)
    # insert reference
    ks_full.append(-1); betas.append(0.0); lo.append(0.0); hi.append(0.0)
    order = np.argsort(ks_full)
    ks_full = np.array(ks_full)[order]
    betas = np.array(betas)[order]
    lo = np.array(lo)[order]
    hi = np.array(hi)[order]

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.axhline(0, color="0.5", lw=1)
    ax.axvline(-0.5, color="0.5", lw=1, ls="--")
    ax.fill_between(ks_full, lo, hi, alpha=0.22, color="C0", step="mid")
    ax.plot(ks_full, betas, "o-", color="C0", lw=1.6, ms=5)
    ax.set_xlabel("Years relative to recreational legalization (k)")
    ax.set_ylabel(f"Coefficient on {outcome}")
    ax.set_title("Event study: dynamic effects of recreational legalization\n"
                 f"Outcome: {outcome}.  Bins: k$\\leq$-5, k$\\geq$+5.  "
                 "Reference: k=-1.  State & year FE; SE clustered by state.",
                 fontsize=10)
    # tick at every integer
    ax.set_xticks(ks_full)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_event_study.png", bbox_inches="tight")
    plt.close(fig)
    return m


# ---------------------------------------------------------------------------
# Figure 4: log outcomes side by side
# ---------------------------------------------------------------------------
def fig_log_outcomes(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharex=True)
    treated_states = sorted(df.loc[df["ever_treated"] == 1, "state"].unique())
    for ax, ycol, title in zip(
        axes,
        ["log_violent_rate", "log_property_rate"],
        ["log(Violent rate)", "log(Property rate)"],
    ):
        # individual treated-state lines, faint red, plus mark their treatment year
        for st in treated_states:
            sub = df[df["state"] == st].sort_values("year")
            ax.plot(sub["year"], sub[ycol], color="C3", alpha=0.45, lw=1)
            # dot at treatment year
            tyear = int(sub["rec_treat_year"].iloc[0])
            yt = sub.loc[sub["year"] == tyear, ycol]
            if not yt.empty:
                ax.plot(tyear, yt.iloc[0], "o", color="C3", ms=4, alpha=0.9)
        # average never-treated trajectory (heavy blue)
        nt = (df[df["ever_treated"] == 0].groupby("year")[ycol].mean())
        ax.plot(nt.index, nt.values, color="C0", lw=2.5, label="Never-treated mean")
        # label treated mean too
        tr = (df[df["ever_treated"] == 1].groupby("year")[ycol].mean())
        ax.plot(tr.index, tr.values, color="C3", lw=2.5, label="Treated mean")
        ax.set_title(title)
        ax.set_xlabel("Year")
        ax.legend(loc="lower left", fontsize=9, frameon=False)
        ax.set_xlim(2000, 2019)
    axes[0].set_ylabel("log(rate per 100k)")
    fig.suptitle("State-level log crime rates. Thin red: treated states (dots = treatment year); "
                 "thick lines: group means.",
                 fontsize=11.5, y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_log_outcomes.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Table 1: summary statistics
# ---------------------------------------------------------------------------
def table_summary(df: pd.DataFrame) -> None:
    cols = ["population", "violent_rate", "property_rate", "murder_rate",
            "burglary_rate", "theft_rate", "vehicle_theft_rate"]
    cols = [c for c in cols if c in df.columns]
    g = df.groupby("ever_treated")[cols].agg(["mean", "std"]).T
    g.columns = ["Never-treated", "Ever-treated"]
    g = g.reset_index().rename(columns={"level_0": "Variable", "level_1": "Stat"})

    pretty = {
        "population": "Population",
        "violent_rate": "Violent crime rate",
        "property_rate": "Property crime rate",
        "murder_rate": "Murder rate",
        "burglary_rate": "Burglary rate",
        "theft_rate": "Larceny-theft rate",
        "vehicle_theft_rate": "Motor vehicle theft rate",
    }
    g["Variable"] = g["Variable"].map(pretty)
    # round
    g["Never-treated"] = g["Never-treated"].map(lambda v: f"{v:,.1f}" if v < 1e6 else f"{v:,.0f}")
    g["Ever-treated"] = g["Ever-treated"].map(lambda v: f"{v:,.1f}" if v < 1e6 else f"{v:,.0f}")

    latex = (
        "\\begin{tabular}{llrr}\n"
        "\\toprule\n"
        "Variable & Stat & Never-treated & Ever-treated \\\\\n"
        "\\midrule\n"
    )
    last_var = None
    for _, row in g.iterrows():
        var = row["Variable"] if row["Variable"] != last_var else ""
        latex += f"{var} & {row['Stat']} & {row['Never-treated']} & {row['Ever-treated']} \\\\\n"
        last_var = row["Variable"]
    latex += "\\bottomrule\n\\end{tabular}\n"
    save_tex_table(latex, TAB / "tab1_summary.tex")


# ---------------------------------------------------------------------------
# Table 2: baseline TWFE regressions
# ---------------------------------------------------------------------------
def table_twfe(df: pd.DataFrame) -> None:
    """Static TWFE regressions across outcomes."""
    results = []
    outcomes = [
        ("log_violent_rate", "log Violent rate"),
        ("log_property_rate", "log Property rate"),
        ("log_murder_rate", "log Murder rate"),
        ("log_burglary_rate", "log Burglary rate"),
    ]
    for col, label in outcomes:
        if col not in df.columns:
            continue
        d = df.dropna(subset=[col, "treat"]).copy()
        m = smf.ols(f"{col} ~ treat + med_legal + C(state) + C(year)", data=d).fit(
            cov_type="cluster", cov_kwds={"groups": d["state"]}
        )
        b, se = m.params["treat"], m.bse["treat"]
        p = m.pvalues["treat"]
        stars = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
        results.append((label, b, se, stars, int(m.nobs)))

    latex = (
        "\\begin{tabular}{lcccc}\n"
        "\\toprule\n"
        " & "
        + " & ".join(["log Violent", "log Property", "log Murder", "log Burglary"])
        + " \\\\\n"
        "\\midrule\n"
        "treat (post $\\times$ ever-treated)"
    )
    for _, b, _, stars, _ in results:
        latex += f" & {b:+.3f}{stars}"
    latex += " \\\\\n"
    for _, _, se, _, _ in results:
        latex += f" & ({se:.3f})"
    latex = latex.replace("treat (post $\\times$ ever-treated)", "treat (post $\\times$ ever-treated)", 1)
    latex += " \\\\\n\\midrule\n"
    # add controls / FE indicators
    latex += "Medical legalization control & " + " & ".join(["Yes"] * len(results)) + " \\\\\n"
    latex += "State FE & " + " & ".join(["Yes"] * len(results)) + " \\\\\n"
    latex += "Year FE  & " + " & ".join(["Yes"] * len(results)) + " \\\\\n"
    latex += "Observations & " + " & ".join(f"{n}" for *_, n in results) + " \\\\\n"
    latex += "\\bottomrule\n\\end{tabular}\n"
    save_tex_table(latex, TAB / "tab2_twfe.tex")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
    df = load_panel()
    fig_timing(df)
    fig_means(df)
    m = fig_event_study(df, outcome="log_violent_rate")
    fig_log_outcomes(df)
    table_summary(df)
    table_twfe(df)
    logging.info("Done. Event-study event-time coefs on log_violent_rate "
                 "available in returned model (R^2=%.3f).", m.rsquared)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
