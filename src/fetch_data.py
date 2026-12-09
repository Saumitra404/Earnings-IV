"""Data ingestion: verify Alpaca options access and fetch earnings + underlying prices."""

from __future__ import annotations

import argparse
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import OptionHistoricalDataClient, StockHistoricalDataClient
from alpaca.data.requests import OptionChainRequest, StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "tickers.csv"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ET_TZ = ZoneInfo("America/New_York")


def load_credentials() -> tuple[str, str]:
    """Load Alpaca API credentials from .env."""
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("ALPACA_API_KEY", "").strip()
    secret_key = os.getenv("ALPACA_SECRET_KEY", "").strip()
    if not api_key or not secret_key:
        raise RuntimeError("Missing ALPACA_API_KEY or ALPACA_SECRET_KEY in .env")
    return api_key, secret_key


def load_tickers(config_path: Path = CONFIG_PATH) -> pd.DataFrame:
    """Load ticker and sector list from CSV."""
    df = pd.read_csv(config_path)
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    df["sector"] = df["sector"].astype(str).str.strip().str.lower()
    return df.drop_duplicates(subset=["ticker"]).reset_index(drop=True)


def verify_options_client(api_key: str, secret_key: str) -> int:
    """Verify Alpaca OptionHistoricalDataClient access and return sample contract count."""
    option_client = OptionHistoricalDataClient(api_key, secret_key)
    chain_req = OptionChainRequest(
        underlying_symbol="AAPL",
        expiration_date_gte=date.today(),
        expiration_date_lte=date.today() + timedelta(days=30),
    )
    chain = option_client.get_option_chain(chain_req)
    if not chain:
        raise RuntimeError("OptionHistoricalDataClient returned zero contracts for AAPL.")
    return len(chain)


def _classify_timing(ts_et: pd.Timestamp) -> str:
    """Classify earnings release timestamp (ET) as BMO, AMC, or INTRADAY."""
    hour_min = ts_et.hour * 60 + ts_et.minute
    if hour_min == 0:
        return "UNKNOWN"
    if hour_min < 9 * 60 + 30:
        return "BMO"
    if hour_min >= 16 * 60:
        return "AMC"
    return "INTRADAY"


def fetch_earnings_dates(
    tickers_df: pd.DataFrame,
    limit: int = 24,
    min_date: str = "2024-02-01",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch earnings calendars via yfinance and return (raw_df, clean_events_df)."""
    frames: list[pd.DataFrame] = []
    for row in tickers_df.itertuples(index=False):
        ed = yf.Ticker(row.ticker).get_earnings_dates(limit=limit)
        if ed is None or ed.empty:
            print(f"[WARN] No earnings dates returned for {row.ticker}")
            continue

        df = ed.reset_index().rename(
            columns={
                "Earnings Date": "earnings_ts",
                "EPS Estimate": "eps_estimate",
                "Reported EPS": "reported_eps",
                "Surprise(%)": "surprise_pct",
            }
        )
        df["ticker"] = row.ticker
        df["sector"] = row.sector
        frames.append(df)

    if not frames:
        raise RuntimeError("No earnings data fetched for any ticker.")

    raw_df = pd.concat(frames, ignore_index=True)
    ts = pd.to_datetime(raw_df["earnings_ts"], utc=True).dt.tz_convert(ET_TZ)
    raw_df["earnings_ts_et"] = ts
    raw_df["announcement_date"] = ts.dt.date
    raw_df["timing"] = ts.apply(_classify_timing)
    raw_df["is_reported"] = raw_df["reported_eps"].notna()

    clean_df = raw_df.loc[
        raw_df["is_reported"] & (raw_df["announcement_date"] >= pd.to_datetime(min_date).date())
    ].copy()
    clean_df = (
        clean_df.sort_values(["ticker", "announcement_date"])
        .drop_duplicates(subset=["ticker", "announcement_date"], keep="last")
        .reset_index(drop=True)
    )

    # Normalize sporadic yfinance INTRADAY/UNKNOWN glitches to the ticker's modal BMO/AMC timing.
    modal_timing = (
        clean_df.loc[clean_df["timing"].isin(["BMO", "AMC"])]
        .groupby("ticker")["timing"]
        .agg(lambda s: s.mode().iat[0])
    )
    bad_mask = ~clean_df["timing"].isin(["BMO", "AMC"])
    clean_df.loc[bad_mask, "timing"] = clean_df.loc[bad_mask, "ticker"].map(modal_timing).fillna("UNKNOWN")
    return raw_df, clean_df


def _fetch_bars_df(
    client: StockHistoricalDataClient,
    symbols: list[str],
    start_dt: datetime,
    end_dt: datetime,
    adjustment: Adjustment,
) -> pd.DataFrame:
    """Fetch daily stock bars from Alpaca for a list of symbols."""
    req = StockBarsRequest(
        symbol_or_symbols=symbols,
        timeframe=TimeFrame.Day,
        start=start_dt,
        end=end_dt,
        adjustment=adjustment,
        feed=DataFeed.IEX,
    )
    bars = client.get_stock_bars(req).df
    if bars.empty:
        return pd.DataFrame()
    df = bars.reset_index()
    df["date"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(ET_TZ).dt.date
    return df


def fetch_underlying_prices(
    api_key: str,
    secret_key: str,
    tickers: list[str],
    start_date: str = "2023-10-01",
    end_date: str | None = None,
) -> pd.DataFrame:
    """Fetch daily raw and split-adjusted OHLCV bars from Alpaca."""
    client = StockHistoricalDataClient(api_key, secret_key)
    start_dt = datetime.fromisoformat(start_date).replace(tzinfo=timezone.utc)
    if end_date:
        end_dt = datetime.fromisoformat(end_date).replace(tzinfo=timezone.utc)
    else:
        end_dt = datetime.now(timezone.utc) - timedelta(minutes=20)

    raw_df = _fetch_bars_df(client, tickers, start_dt, end_dt, Adjustment.RAW)
    split_df = _fetch_bars_df(client, tickers, start_dt, end_dt, Adjustment.SPLIT)

    if raw_df.empty or split_df.empty:
        raise RuntimeError("Alpaca returned empty underlying price bars.")

    merged = raw_df.merge(
        split_df[["symbol", "date", "open", "high", "low", "close", "volume"]],
        on=["symbol", "date"],
        how="inner",
        suffixes=("_raw", "_split"),
    )
    merged = merged.rename(columns={"symbol": "ticker"}).sort_values(["ticker", "date"])
    return merged.reset_index(drop=True)


def attach_reaction_dates(events_df: pd.DataFrame, prices_df: pd.DataFrame) -> pd.DataFrame:
    """Map each earnings announcement to its pre-event close date and post-event reaction date."""
    trading_dates = sorted(prices_df["date"].unique())
    date_pos = {d: i for i, d in enumerate(trading_dates)}

    pre_dates: list[object] = []
    react_dates: list[object] = []
    for row in events_df.itertuples(index=False):
        ann = row.announcement_date
        # Find first trading day on or after announcement_date
        idx = next((i for i, d in enumerate(trading_dates) if d >= ann), None)
        if idx is None or idx == 0:
            pre_dates.append(pd.NA)
            react_dates.append(pd.NA)
            continue

        if row.timing == "BMO":
            # Announced before market open on trading_dates[idx]:
            # pre-event close is prior trading day, reaction happens on trading_dates[idx].
            pre_dates.append(trading_dates[idx - 1])
            react_dates.append(trading_dates[idx])
        elif row.timing == "AMC":
            # Announced after close on trading_dates[idx] (if ann is trading day):
            # pre-event close is trading_dates[idx], reaction happens next trading day.
            if ann in date_pos and idx + 1 < len(trading_dates):
                pre_dates.append(trading_dates[idx])
                react_dates.append(trading_dates[idx + 1])
            else:
                pre_dates.append(pd.NA)
                react_dates.append(pd.NA)
        else:
            pre_dates.append(pd.NA)
            react_dates.append(pd.NA)

    out = events_df.copy()
    out["pre_event_date"] = pre_dates
    out["reaction_date"] = react_dates
    return out


def save_outputs(
    earnings_raw: pd.DataFrame,
    earnings_clean: pd.DataFrame,
    prices_df: pd.DataFrame,
) -> None:
    """Persist raw and processed datasets as Parquet files."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    earnings_raw.to_parquet(RAW_DIR / "earnings_dates_raw.parquet", index=False)
    prices_df.to_parquet(RAW_DIR / "underlying_prices.parquet", index=False)
    earnings_clean.to_parquet(PROCESSED_DIR / "earnings_events.parquet", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Alpaca options access and fetch earnings + prices.")
    parser.add_argument("--verify-only", action="store_true", help="Only test Alpaca options client.")
    parser.add_argument("--start-date", default="2023-10-01", help="Start date for price bars.")
    parser.add_argument("--min-event-date", default="2024-02-01", help="Earliest earnings date.")
    args = parser.parse_args()

    api_key, secret_key = load_credentials()
    print("Verifying Alpaca options client...")
    contract_count = verify_options_client(api_key, secret_key)
    print(f"Alpaca Options OK | AAPL_contracts_30d={contract_count}")
    if args.verify_only:
        return

    tickers_df = load_tickers()
    tickers = tickers_df["ticker"].tolist()
    print(f"Fetching earnings dates for {len(tickers)} tickers...")
    earnings_raw, earnings_clean = fetch_earnings_dates(tickers_df, min_date=args.min_event_date)

    print(f"Fetching daily underlying bars from {args.start_date}...")
    prices_df = fetch_underlying_prices(api_key, secret_key, tickers, start_date=args.start_date)
    earnings_clean = attach_reaction_dates(earnings_clean, prices_df)

    save_outputs(earnings_raw, earnings_clean, prices_df)
    print(
        f"Saved: {len(earnings_raw)} raw earnings rows, "
        f"{len(earnings_clean)} clean post-{args.min_event_date} events, "
        f"{len(prices_df)} underlying price rows."
    )


if __name__ == "__main__":
    main()
