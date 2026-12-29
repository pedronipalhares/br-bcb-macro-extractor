"""
Brazil Macro / Financial Backbone Extractor (BCB SGS API)

Pulls the high-signal macro and financial series from Banco Central do Brasil's
SGS (Sistema Gerenciador de Series Temporais). Free, public JSON API; no key
required.

Source: https://api.bcb.gov.br/dados/serie/bcdata.sgs.{CODE}/dados?formato=json

Series covered (10 daily + 7 monthly):

  Daily (BR_BCB_MACRO_DAILY.csv):
    1     FX BRL/USD PTAX sell
    11    Selic effective rate (% a.d.)
    12    CDI rate (% a.d.)
    432   Selic target rate (% a.a.)
    21619 FX BRL/EUR PTAX sell

  Monthly (BR_BCB_MACRO_MONTHLY.csv):
    188   IGP-DI monthly variation (%)
    189   IGP-M monthly variation (%)
    190   IPA-M monthly variation (%)
    191   INCC-M monthly variation (%)
    1788  Monetary base (R$ thousand)
    4189  Selic target rate (% a.a., monthly)
    4393  Capacity utilization - manufacturing (%, NUCI/FGV)
    22707 Trade balance - monthly (US$ million)
    24364 IBC-Br - GDP monthly proxy (index)
    24369 Unemployment rate - PNAD Continua (%)

Notes:
  - We deliberately skip SGS 433 (IPCA monthly variation): IPCA is already
    covered by extractors/br_ipca.py via IBGE SIDRA, which produces both the
    full disaggregated panel and a BR_INFLATION YoY sidecar.
  - We deliberately skip SGS 10 (FX BRL/USD PTAX buy): the series stops in 2000
    on the SGS endpoint, so it is not a useful daily backbone signal.

Output:
  BR_BCB_MACRO_DAILY.csv    long format (Date, Series_Code, Series_Name, Frequency, Unit, Value)
  BR_BCB_MACRO_MONTHLY.csv  long format (Date, Series_Code, Series_Name, Frequency, Unit, Value)

History strategy:
  - First run / when CSV missing: full history from each SGS series.
  - Subsequent runs: last 18 months of data (overwrite). The BCB endpoint is
    cheap, so we just refetch a rolling window and merge with what is on disk.
"""

import sys
import os
import logging
import time
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Standard import header (per repo convention).
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from import_utils import get_api_key, save_dataset, get_datasets_dir  # noqa: E402,F401
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))
from offline_io import track_run, record_series  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

BASE_URL = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados?formato=json"
BASE_URL_RANGE = (
    "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados"
    "?formato=json&dataInicial={start}&dataFinal={end}"
)

# (code, name, frequency, unit)
SERIES_DAILY = [
    (1,     "FX BRL/USD PTAX sell",          "Daily", "BRL/USD"),
    (11,    "Selic effective rate",          "Daily", "% a.d."),
    (12,    "CDI rate",                      "Daily", "% a.d."),
    (432,   "Selic target rate",             "Daily", "% a.a."),
    (21619, "FX BRL/EUR PTAX sell",          "Daily", "BRL/EUR"),
]

SERIES_MONTHLY = [
    (188,   "IGP-DI monthly variation",      "Monthly", "%"),
    (189,   "IGP-M monthly variation",       "Monthly", "%"),
    (190,   "IPA-M monthly variation",       "Monthly", "%"),
    (191,   "INCC-M monthly variation",      "Monthly", "%"),
    (1788,  "Monetary base",                 "Monthly", "R$ thousand"),
    (4189,  "Selic target rate (monthly)",   "Monthly", "% a.a."),
    (4393,  "NUCI manufacturing (FGV)",      "Monthly", "%"),
    (22707, "Trade balance",                 "Monthly", "US$ million"),
    (24364, "IBC-Br (GDP monthly proxy)",    "Monthly", "Index"),
    (24369, "Unemployment rate (PNAD-C)",    "Monthly", "%"),
]


def _build_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=4,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "data-extratos/br_bcb_macro (https://github.com/)"})
    return session


def _request_window(session: requests.Session, code: int, start_dt: datetime, end_dt: datetime) -> list:
    """Single SGS request with explicit window. Returns parsed JSON list (possibly empty).

    BCB occasionally returns HTTP 200 with an HTML error page when throttled;
    we retry with backoff on those.
    """
    url = BASE_URL_RANGE.format(
        code=code,
        start=start_dt.strftime("%d/%m/%Y"),
        end=end_dt.strftime("%d/%m/%Y"),
    )
    last_err = None
    for attempt in range(5):
        try:
            resp = session.get(url, timeout=60)
            if resp.status_code == 404:
                return []
            resp.raise_for_status()
            return resp.json()
        except (ValueError, requests.HTTPError) as e:
            last_err = e
            wait = 2 ** attempt + 0.5
            time.sleep(wait)
    raise RuntimeError(
        f"SGS {code} window {start_dt.date()}-{end_dt.date()} failed after retries: {last_err}"
    )


def _fetch_series(session: requests.Session, code: int, name: str, freq: str, unit: str,
                  incremental: bool) -> pd.DataFrame:
    """Fetch one SGS series.

    Daily series at the SGS endpoint reject open-ended (no-date) and >10-year
    windows with HTTP 406. We chunk daily series into ~8-year windows.

    - incremental=True: pull only the last ~18 months (single request).
    - incremental=False: full history. Daily -> chunked since 1980. Monthly ->
      single open-ended request (no window cap).
    """
    end_dt = datetime.today()
    payload: list = []

    if incremental:
        start_dt = end_dt - timedelta(days=550)  # ~18 months
        payload = _request_window(session, code, start_dt, end_dt)
    elif freq == "Daily":
        # Chunk into 8-year windows back to 1980. Skip empty windows (some series start later).
        chunk_years = 8
        cur_end = end_dt
        cur_start = end_dt.replace(year=end_dt.year - chunk_years)
        floor = datetime(1980, 1, 1)
        while cur_end > floor:
            if cur_start < floor:
                cur_start = floor
            chunk = _request_window(session, code, cur_start, cur_end)
            if chunk:
                payload.extend(chunk)
            elif cur_start <= floor:
                break
            cur_end = cur_start - timedelta(days=1)
            cur_start = cur_end.replace(year=max(cur_end.year - chunk_years, floor.year))
            if cur_end <= floor:
                break
    else:
        # Monthly: open-ended works.
        url = BASE_URL.format(code=code)
        resp = session.get(url, timeout=60)
        resp.raise_for_status()
        try:
            payload = resp.json()
        except ValueError:
            raise RuntimeError(f"SGS {code} returned non-JSON payload.")

    if not isinstance(payload, list) or not payload:
        logger.warning(f"SGS {code} ({name}): empty payload, skipping.")
        return pd.DataFrame(columns=["Date", "Series_Code", "Series_Name", "Frequency", "Unit", "Value"])

    df = pd.DataFrame(payload)
    df["Date"] = pd.to_datetime(df["data"], format="%d/%m/%Y", errors="coerce")
    df["Value"] = pd.to_numeric(df["valor"], errors="coerce")
    df = df.dropna(subset=["Date", "Value"]).copy()
    df["Series_Code"] = code
    df["Series_Name"] = name
    df["Frequency"] = freq
    df["Unit"] = unit
    df = df[["Date", "Series_Code", "Series_Name", "Frequency", "Unit", "Value"]]
    df = df.sort_values("Date").reset_index(drop=True)
    logger.info(f"SGS {code:>6} {name:<35} rows={len(df):>6} "
                f"{df['Date'].min().date()} -> {df['Date'].max().date()}")
    return df


def _merge_with_existing(new_df: pd.DataFrame, filename: str) -> pd.DataFrame:
    """If the CSV already exists, union with new_df and de-dupe (Date, Series_Code).

    Newer rows (from `new_df`) win on conflicts so revisions propagate.
    """
    out_path = get_datasets_dir() / filename
    if not out_path.exists() or new_df.empty:
        return new_df
    try:
        old = pd.read_csv(out_path)
        old["Date"] = pd.to_datetime(old["Date"], errors="coerce")
        old = old.dropna(subset=["Date"])
        combined = pd.concat([old, new_df], ignore_index=True)
        combined = (
            combined.sort_values(["Date"])
            .drop_duplicates(subset=["Date", "Series_Code"], keep="last")
            .sort_values(["Series_Code", "Date"])
            .reset_index(drop=True)
        )
        return combined
    except Exception as e:
        logger.warning(f"Could not merge with existing {filename}: {e}. Falling back to fresh data.")
        return new_df


def _fetch_group(series_list, session, incremental, max_workers=3) -> pd.DataFrame:
    frames = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {
            ex.submit(_fetch_series, session, code, name, freq, unit, incremental):
                (code, name) for (code, name, freq, unit) in series_list
        }
        for fut in as_completed(futures):
            code, name = futures[fut]
            try:
                frames.append(fut.result())
            except Exception as e:
                logger.error(f"SGS {code} ({name}) failed: {e}")
    if not frames:
        return pd.DataFrame(columns=["Date", "Series_Code", "Series_Name", "Frequency", "Unit", "Value"])
    return pd.concat(frames, ignore_index=True)


def run():
    """Entry point."""
    with track_run("br_bcb_macro") as stats:
        t0 = datetime.now()
        logger.info("Starting BCB SGS macro extraction")
        session = _build_session()

        daily_path = get_datasets_dir() / "BR_BCB_MACRO_DAILY.csv"
        monthly_path = get_datasets_dir() / "BR_BCB_MACRO_MONTHLY.csv"
        daily_incremental = daily_path.exists()
        monthly_incremental = monthly_path.exists()
        logger.info(
            f"Mode: daily={'incremental' if daily_incremental else 'full'}, "
            f"monthly={'incremental' if monthly_incremental else 'full'}"
        )

        # Daily group
        df_d_new = _fetch_group(SERIES_DAILY, session, incremental=daily_incremental)
        df_d = _merge_with_existing(df_d_new, "BR_BCB_MACRO_DAILY.csv")
        if not df_d.empty:
            df_d["Date"] = pd.to_datetime(df_d["Date"]).dt.strftime("%Y-%m-%d")
            save_dataset(df_d, "BR_BCB_MACRO_DAILY.csv", index=False)
            logger.info(f"Saved BR_BCB_MACRO_DAILY.csv ({len(df_d)} rows, {df_d['Series_Code'].nunique()} series)")

        # Monthly group
        df_m_new = _fetch_group(SERIES_MONTHLY, session, incremental=monthly_incremental)
        df_m = _merge_with_existing(df_m_new, "BR_BCB_MACRO_MONTHLY.csv")
        if not df_m.empty:
            df_m["Date"] = pd.to_datetime(df_m["Date"]).dt.strftime("%Y-%m-%d")
            save_dataset(df_m, "BR_BCB_MACRO_MONTHLY.csv", index=False)
            logger.info(f"Saved BR_BCB_MACRO_MONTHLY.csv ({len(df_m)} rows, {df_m['Series_Code'].nunique()} series)")

        # Offline compatibility: one series per SGS code.
        for df_all, group in [(df_d_new, "DAILY"), (df_m_new, "MONTHLY")]:
            if df_all.empty:
                continue
            df_all = df_all.copy()
            df_all["Date"] = pd.to_datetime(df_all["Date"])
            for code, sub in df_all.groupby("Series_Code"):
                series_id = f"BR_BCB_SGS_{int(code)}"
                payload = sub[["Date", "Value"]].rename(columns={"Date": "date", "Value": "value"})
                payload = payload.dropna(subset=["value"])
                try:
                    result = record_series(payload, series_id=series_id, run_id=stats["run_id"])
                    stats["rows_written"] += result.rows_written
                    stats["rows_added"]   += result.rows_added
                    stats["rows_revised"] += result.rows_revised
                except Exception as e:
                    logger.warning(f"Offline compatibility hook {series_id}: {e}")

        elapsed = (datetime.now() - t0).total_seconds()
        logger.info(f"Done in {elapsed:.1f}s")


if __name__ == "__main__":
    run()
