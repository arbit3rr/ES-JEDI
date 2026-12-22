"""Extract the daily profiles of the test cases from real data into profiles.csv (all complete days of 2026, 96 values of 15 min
per day, by start time).

Source: ENTSO-E Transparency Platform, bidding zone NL, 2026 (data/nl2026, valid until 10 December 2026):
    TOTAL_LOAD_DAYAHEAD.csv              actual total load and its day-ahead forecast
    AGGREGATED_GENERATION_PER_TYPE.csv   solar generation
    ENERGY_PRICES.csv                    day-ahead prices (15-min market time unit)
The load, its forecast and the solar generation are divided by the maximum of the actual value over the whole data set, i.e.,
they are a share of the annual peak. Only the shape of the solar profile is meaningful, since the reported solar generation covers
only part of the installed capacity. The prices are in EUR/MWh. A day is kept if all four series have 96 values, which excludes the
two days with a change of the daylight saving time and the incomplete days at the end of the data.

Run from the repository root: python data/make_profiles.py
"""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent
SOURCE = DATA / "nl2026"


def _entsoe(df, column):
    """Series indexed by the start of each 15-min interval (local time)."""
    start = df["MTU (CET/CEST)"].str.replace(r" \(CET\)| \(CEST\)", "", regex=True).str.split(" - ").str[0]
    s = pd.Series(pd.to_numeric(df[column], errors="coerce").to_numpy(),
                  index=pd.to_datetime(start, format="mixed", dayfirst=True))
    return s[~s.index.duplicated()].sort_index().dropna()


def main():
    generation = pd.read_csv(SOURCE / "AGGREGATED_GENERATION_PER_TYPE.csv")
    total_load = pd.read_csv(SOURCE / "TOTAL_LOAD_DAYAHEAD.csv")
    load = _entsoe(total_load, "Actual Total Load (MW)")
    load_forecast = _entsoe(total_load, "Day-ahead Total Load Forecast (MW)")
    pv = _entsoe(generation[generation["Production Type"] == "Solar"], "Generation (MW)")
    price = _entsoe(pd.read_csv(SOURCE / "ENERGY_PRICES.csv"), "Day-ahead Price (EUR/MWh)")

    series = {"load": load / load.max(), "load_forecast": load_forecast / load.max(), "pv": pv / pv.max(), "price": price}
    frame = pd.DataFrame(series).dropna()
    counts = frame.groupby(frame.index.normalize()).size()
    frame = frame[frame.index.normalize().isin(counts.index[counts == 96])]
    out = pd.DataFrame({"date": frame.index.strftime("%Y-%m-%d"), "time": frame.index.strftime("%H:%M"),
                        **{c: frame[c].to_numpy() for c in series}})
    out[["load", "load_forecast", "pv"]] = out[["load", "load_forecast", "pv"]].round(4)
    out.to_csv(DATA / "profiles.csv", index=False)
    print(f"{out.date.nunique()} days from {out.date.iloc[0]} to {out.date.iloc[-1]}")


if __name__ == "__main__":
    main()
