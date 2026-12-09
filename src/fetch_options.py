"""Fetch historical T1/T2 option contracts and daily bars around earnings windows."""

from __future__ import annotations

import argparse
import re
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, TypeVar

import pandas as pd
from alpaca.common.exceptions import APIError
from alpaca.data.historical import OptionHistoricalDataClient
from alpaca.data.requests import OptionBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import AssetStatus
from alpaca.trading.requests import GetOptionContractsRequest

from src.fetch_data import ET_TZ, PROCESSED_DIR, RAW_DIR, load_credentials

T = TypeVar("T")


def _call_with_retry(fn: Callable[[], T], max_retries: int = 5, base_sleep: float = 2.0) -> T:
    """Execute an Alpaca API call with exponential backoff on rate limits."""
    for attempt in range(max_retries):
        try:
            return fn()
        except APIError as exc:
            status_code = getattr(exc, "status_code", None)
            if status_code == 429 or "429" in str(exc):
                wait_s = base_sleep * (2**attempt)
                print(f"[RATE LIMIT] sleeping {wait_s:.1f}s...")
                time.sleep(wait_s)
                continue
            raise
    return fn()


def _statuses_for_range(exp_start: date, exp_end: date) -> list[AssetStatus]:
    """Select INACTIVE and/or ACTIVE contract statuses covering an expiration range."""
    today = date.today()
    statuses: list[AssetStatus] = []
    if exp_start < today:
        statuses.append(AssetStatus.INACTIVE)
    if exp_end >= today:
        statuses.append(AssetStatus.ACTIVE)
    return statuses


def fetch_contracts_for_event(
    trading_client: TradingClient,
    ticker: str,
    exp_start: date,
    exp_end: date,
    strike_min: float,
    strike_max: float,
) -> list[dict[str, object]]:
    """Query Alpaca for all contracts matching ticker, expiry range, and strike bounds."""
    rows: list[dict[str, object]] = []
    std_pattern = re.compile(rf"^{re.escape(ticker)}\d{{6,7}}[CP]\d{{8}}$")
    for status in _statuses_for_range(exp_start, exp_end):
        page_token: str | None = None
        while True:
            req = GetOptionContractsRequest(
                underlying_symbols=[ticker],
                status=status,
                expiration_date_gte=exp_start,
                expiration_date_lte=exp_end,
                strike_price_gte=f"{strike_min:.2f}",
                strike_price_lte=f"{strike_max:.2f}",
                limit=1000,
                page_token=page_token,
            )
            res = _call_with_retry(lambda r=req: trading_client.get_option_contracts(r))
            for c in res.option_contracts:
                if not std_pattern.match(c.symbol):
                    continue
                rows.append(
                    {
                        "symbol": c.symbol,
                        "expiration_date": c.expiration_date,
                        "strike_price": float(c.strike_price),
                        "option_type": c.type.value.lower(),
                    }
                )
            page_token = res.next_page_token
            if not page_token:
                break
    return rows


def select_t1_t2_contracts(contracts: list[dict[str, object]]) -> pd.DataFrame:
    """Keep only T1 (earliest expiry) and T2 (first expiry >= T1 + 7 days)."""
    if not contracts:
        return pd.DataFrame()

    df = pd.DataFrame(contracts).drop_duplicates(subset=["symbol"]).copy()
    expiries = sorted(df["expiration_date"].unique())
    if not expiries:
        return pd.DataFrame()

    t1 = expiries[0]
    t2_candidates = [e for e in expiries if e >= t1 + timedelta(days=7)]
    t2 = t2_candidates[0] if t2_candidates else (expiries[1] if len(expiries) > 1 else None)

    role_map = {t1: "T1"}
    if t2 is not None:
        role_map[t2] = "T2"

    selected = df.loc[df["expiration_date"].isin(role_map)].copy()
    selected["expiry_role"] = selected["expiration_date"].map(role_map)
    return selected.reset_index(drop=True)


def fetch_bars_for_symbols(
    option_client: OptionHistoricalDataClient,
    symbols: list[str],
    start_date: date,
    end_date: date,
    chunk_size: int = 50,
) -> pd.DataFrame:
    """Fetch daily option bars for a list of OCC symbols over [start_date, end_date]."""
    if not symbols:
        return pd.DataFrame()

    start_dt = datetime.combine(start_date, datetime.min.time(), tzinfo=timezone.utc)
    end_dt = datetime.combine(end_date + timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc)

    frames: list[pd.DataFrame] = []
    for i in range(0, len(symbols), chunk_size):
        batch = symbols[i : i + chunk_size]
        req = OptionBarsRequest(
            symbol_or_symbols=batch,
            timeframe=TimeFrame.Day,
            start=start_dt,
            end=end_dt,
        )
        barset = _call_with_retry(lambda r=req: option_client.get_option_bars(r))
        df = barset.df
        if df is not None and not df.empty:
            frames.append(df.reset_index())

    if not frames:
        return pd.DataFrame()

    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["timestamp"], utc=True).dt.tz_convert(ET_TZ).dt.date
    return out


def build_event_windows(
    events_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    pre_days: int = 10,
    post_days: int = 5,
) -> pd.DataFrame:
    """Attach trading-day window bounds and +/-12% spot range for each event."""
    trading_dates = sorted(prices_df["date"].unique())
    date_pos = {d: i for i, d in enumerate(trading_dates)}

    rows: list[dict[str, object]] = []
    for ev in events_df.itertuples(index=False):
        pre_d = ev.pre_event_date
        react_d = ev.reaction_date
        if pd.isna(pre_d) or pd.isna(react_d) or pre_d not in date_pos or react_d not in date_pos:
            continue

        start_idx = max(0, date_pos[pre_d] - pre_days)
        end_idx = min(len(trading_dates) - 1, date_pos[react_d] + post_days)
        w_start = trading_dates[start_idx]
        w_end = trading_dates[end_idx]

        spot_slice = prices_df.loc[
            (prices_df["ticker"] == ev.ticker)
            & (prices_df["date"] >= w_start)
            & (prices_df["date"] <= w_end),
            "close_raw",
        ]
        if spot_slice.empty:
            continue

        rows.append(
            {
                "event_id": f"{ev.ticker}_{ev.announcement_date}",
                "ticker": ev.ticker,
                "sector": ev.sector,
                "announcement_date": ev.announcement_date,
                "timing": ev.timing,
                "pre_event_date": pre_d,
                "reaction_date": react_d,
                "window_start": w_start,
                "window_end": w_end,
                "strike_min": round(float(spot_slice.min()) * 0.88, 2),
                "strike_max": round(float(spot_slice.max()) * 1.12, 2),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch historical T1/T2 option contracts and daily bars.")
    parser.add_argument("--limit-events", type=int, default=0, help="Optional max events for testing.")
    parser.add_argument("--tickers", nargs="*", default=None, help="Optional subset of tickers.")
    args = parser.parse_args()

    api_key, secret_key = load_credentials()
    trading_client = TradingClient(api_key, secret_key, paper=True)
    option_client = OptionHistoricalDataClient(api_key, secret_key)

    events_df = pd.read_parquet(PROCESSED_DIR / "earnings_events.parquet")
    prices_df = pd.read_parquet(RAW_DIR / "underlying_prices.parquet")

    if args.tickers:
        wanted = {t.upper() for t in args.tickers}
        events_df = events_df.loc[events_df["ticker"].isin(wanted)].copy()

    windows_df = build_event_windows(events_df, prices_df)
    if args.limit_events > 0:
        windows_df = windows_df.head(args.limit_events).copy()

    print(f"Fetching T1/T2 option contracts and bars for {len(windows_df)} events...")
    contract_frames: list[pd.DataFrame] = []
    bar_frames: list[pd.DataFrame] = []

    for idx, win in enumerate(windows_df.itertuples(index=False), start=1):
        raw_contracts = fetch_contracts_for_event(
            trading_client,
            ticker=win.ticker,
            exp_start=win.reaction_date + timedelta(days=1),
            exp_end=win.reaction_date + timedelta(days=45),
            strike_min=win.strike_min,
            strike_max=win.strike_max,
        )
        selected = select_t1_t2_contracts(raw_contracts)
        if selected.empty:
            print(f"[WARN] {win.event_id}: no T1/T2 contracts found")
            continue

        selected["event_id"] = win.event_id
        selected["ticker"] = win.ticker
        selected["announcement_date"] = win.announcement_date
        selected["pre_event_date"] = win.pre_event_date
        selected["reaction_date"] = win.reaction_date
        selected["window_start"] = win.window_start
        selected["window_end"] = win.window_end
        contract_frames.append(selected)

        bars = fetch_bars_for_symbols(
            option_client,
            symbols=selected["symbol"].tolist(),
            start_date=win.window_start,
            end_date=win.window_end,
        )
        if not bars.empty:
            bar_frames.append(bars)

        if idx % 15 == 0 or idx == len(windows_df):
            print(f"  [{idx}/{len(windows_df)}] {win.event_id}: {len(selected)} contracts, {len(bars)} bar rows")

    if not contract_frames or not bar_frames:
        raise RuntimeError("No option contracts or bars fetched.")

    contracts_out = pd.concat(contract_frames, ignore_index=True)
    bars_out = (
        pd.concat(bar_frames, ignore_index=True)
        .drop_duplicates(subset=["symbol", "date"])
        .sort_values(["symbol", "date"])
        .reset_index(drop=True)
    )

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    contracts_out.to_parquet(RAW_DIR / "option_contracts.parquet", index=False)
    bars_out.to_parquet(RAW_DIR / "option_bars.parquet", index=False)
    print(f"Saved {len(contracts_out)} event-contract rows and {len(bars_out)} unique option bar rows.")


if __name__ == "__main__":
    main()
