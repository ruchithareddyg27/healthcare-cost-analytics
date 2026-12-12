"""Run the SQL files in ``sql/`` with DuckDB, straight over the Parquet data."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from .data import DATA_DIR, ensure_data

SQL_DIR = Path(__file__).resolve().parents[2] / "sql"


def query(name: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    ensure_data(data_dir)
    text = (SQL_DIR / f"{name}.sql").read_text().replace("{data}", data_dir.as_posix())
    with duckdb.connect() as con:
        return con.sql(text).df()
