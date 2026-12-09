"""Download FDIC data into data/raw/ (public, no key needed).

- failures.json: every failed bank (FDIC BankFind failures API)
- financials_YYYYMMDD.json: every insured bank's quarterly call-report figures for one quarter
  (FDIC BankFind financials API), Q1 2005 to the latest quarter published.
"""
import json
import time
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)
API = "https://api.fdic.gov/banks"
FIELDS = ("CERT,REPDTE,NAMEFULL,STNAME,BKCLASS,ASSET,DEP,EQ,EQV,ROA,NIMY,INTEXPY,NCLNLSR,NTLNLSR,"
          "ELNATRY,LNATRESR,RBC1AAJ,RBCRWAJ,LNLSDEPR,LNLSNET,LNRECONS,LNRENRES,LNREMULT,BRO,DEPUNINS,"
          "CHBAL,SC,ORE,P3ASSET,P9ASSET,NAASSET")


def get(url):
    for _ in range(4):
        try:
            return json.loads(urllib.request.urlopen(url, timeout=120).read())
        except Exception:
            time.sleep(3)
    raise RuntimeError(url)


def quarters(start=2005, end=2026):
    for y in range(start, end + 1):
        for md in ("0331", "0630", "0930", "1231"):
            yield f"{y}{md}"


def main():
    f = get(f"{API}/failures?limit=10000&fields=CERT,NAME,FAILDATE,FAILYR,RESTYPE,RESTYPE1,"
            f"QBFASSET,QBFDEP,CHCLASS1,CITYST,COST&format=json")
    (RAW / "failures.json").write_text(json.dumps(f))
    for q in quarters():
        out = RAW / f"financials_{q}.json"
        if out.exists():
            continue
        d = get(f"{API}/financials?filters=REPDTE:{q}&fields={FIELDS}&limit=10000&format=json")
        if d["meta"]["total"] == 0:
            print("no data for", q, "- stopping")
            break
        assert d["meta"]["total"] <= 10000, q
        out.write_text(json.dumps([r["data"] for r in d["data"]]))
        print(q, d["meta"]["total"], flush=True)
        time.sleep(0.3)


if __name__ == "__main__":
    main()
