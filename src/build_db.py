"""Load the FDIC downloads into SQLite (data/banks.db) and create the feature view.

Tables: call_reports (one row per bank per quarter), failures (one row per failed bank).
View:   v_features (sql/features.sql): warning ratios plus the label fails_within_1y.
"""
import json
import sqlite3
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
DB = ROOT / "data" / "banks.db"

COLS = ["CERT", "REPDTE", "NAMEFULL", "STNAME", "BKCLASS", "ASSET", "DEP", "EQ", "EQV", "ROA", "NIMY",
        "INTEXPY", "NCLNLSR", "NTLNLSR", "ELNATRY", "LNATRESR", "RBC1AAJ", "RBCRWAJ", "LNLSDEPR", "LNLSNET",
        "LNRECONS", "LNRENRES", "LNREMULT", "BRO", "DEPUNINS", "CHBAL", "SC", "ORE", "P3ASSET", "P9ASSET",
        "NAASSET"]


def iso(d):
    return datetime.strptime(d, "%Y%m%d").strftime("%Y-%m-%d")


def main():
    if DB.exists():
        DB.unlink()
    con = sqlite3.connect(DB)
    cols_sql = ", ".join(f"{c.lower()} {'TEXT' if c in ('REPDTE', 'NAMEFULL', 'STNAME', 'BKCLASS') else 'REAL'}"
                         for c in COLS)
    con.execute(f"CREATE TABLE call_reports ({cols_sql}, PRIMARY KEY (cert, repdte))")
    n = 0
    for f in sorted(RAW.glob("financials_*.json")):
        rows = json.loads(f.read_text())
        con.executemany(f"INSERT OR IGNORE INTO call_reports VALUES ({','.join('?' * len(COLS))})",
                        [[iso(r[c]) if c == "REPDTE" else r.get(c) for c in COLS] for r in rows])
        n += len(rows)
    fails = [r["data"] for r in json.loads((RAW / "failures.json").read_text())["data"]]
    con.execute("CREATE TABLE failures (cert INTEGER PRIMARY KEY, name TEXT, faildate TEXT, restype TEXT, "
                "assets_at_failure REAL)")
    rows = []
    for r in fails:
        if r.get("RESTYPE") != "FAILURE" or r.get("CERT") is None:
            continue
        rows.append((r["CERT"], r["NAME"], datetime.strptime(r["FAILDATE"], "%m/%d/%Y").strftime("%Y-%m-%d"),
                     r["RESTYPE"], r.get("QBFASSET")))
    con.executemany("INSERT OR REPLACE INTO failures VALUES (?,?,?,?,?)", rows)
    con.executescript((ROOT / "sql" / "features.sql").read_text())
    con.execute("CREATE INDEX idx_cr_repdte ON call_reports (repdte)")
    con.commit()
    q = con.execute("SELECT COUNT(DISTINCT cert), COUNT(*) FROM call_reports").fetchone()
    print(f"Loaded {n:,} bank-quarters ({q[0]:,} banks); {len(rows):,} failures")
    con.close()


if __name__ == "__main__":
    main()
