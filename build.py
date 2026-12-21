"""SET sector Relative Rotation Graph, daily, from TradingView.

Each SET sector index (SET:AGRI, SET:BANK, ...) is scored against the SET Index
(SET:SET) on daily closes. Method = the usual z-score replication of JdK
RS-Ratio / RS-Momentum (the exact JdK formula is licensed, not published):

    RS          = 100 * sector / SET
    RS-Ratio    = 100 + z-score of RS over WINDOW sessions
    RS-Momentum = 100 + z-score of the ROC-session change of RS-Ratio, over WINDOW

FINISHED SESSIONS ONLY: the SET closes at 16:30 Bangkok (closing auction ends ~16:40), so
today's bar is used only from CLOSE_HHMM (17:00) on. The scheduled 18:00 run plots that day's
close; a run before 17:00 drops today's still-forming bar and plots the previous session.

    python build.py [outdir]        # default outdir = _site
"""
import json, math, os, sys
from datetime import datetime, timedelta, timezone

import pandas as pd

import tvfeed

ICT = timezone(timedelta(hours=7))
CLOSE_HHMM = "17:00"                     # today's bar counts as final from this Bangkok time
BENCH = ("SET", "SET Index")
WINDOW, ROC, HISTORY = 60, 10, 130     # z-score window, momentum span, sessions kept for the date slider
DEFAULT_TAIL = 2

# code, name as shown, group. "main" = the 17 sectors on the user's Bloomberg chart.
SECTORS = [
    ("PETRO", "Petrochemicals & Chemicals", "main"),
    ("AGRI", "Agribusiness", "main"),
    ("ETRON", "Electronic Components", "main"),
    ("CONS", "Construction Services", "main"),
    ("CONMAT", "Construction Materials", "main"),
    ("AUTO", "Automotive", "main"),
    ("FOOD", "Food & Beverage", "main"),
    ("TOURISM", "Tourism & Leisure", "main"),
    ("ENERG", "Energy & Utilities", "main"),
    ("INSUR", "Insurance", "main"),
    ("ICT", "Information & Communication Technology", "main"),
    ("PKG", "Packaging", "main"),
    ("FIN", "Finance & Securities", "main"),
    ("TRANS", "Transportation & Logistics", "main"),
    ("BANK", "Banking", "main"),
    ("HELTH", "Health Care Services", "main"),
    ("COMM", "Commerce", "main"),
    ("PROP", "Property Development", "other"),
    ("PF_REIT", "Property Fund & REITs", "other"),
    ("MEDIA", "Media & Publishing", "other"),
    ("PROF", "Professional Services", "other"),
    ("FASHION", "Fashion", "other"),
    ("HOME", "Home & Office Products", "other"),
    ("PERSON", "Personal Products & Pharmaceuticals", "other"),
    ("IMM", "Industrial Materials & Machinery", "other"),
    ("PAPER", "Paper & Printing Materials", "other"),
    ("STEEL", "Steel & Metal Products", "other"),
]


def log(m):
    print(m, flush=True)


def zscore(s):
    return 100 + (s - s.rolling(WINDOW).mean()) / s.rolling(WINDOW).std()


def fetch():
    syms = [f"SET:{BENCH[0]}"] + [f"SET:{c}" for c, _, _ in SECTORS]
    for attempt in (1, 2):
        got = tvfeed.tv_daily(syms, n=600, timeout=40)
        bad = [s for s, v in got.items() if isinstance(v, str) or len(v) < 200]
        if not bad:
            break
        log(f"attempt {attempt}: no bars for {', '.join(bad)}")
        if attempt == 1:
            retry = tvfeed.tv_daily(bad, n=600, timeout=40)
            got.update(retry)
            bad = [s for s, v in got.items() if isinstance(v, str) or len(v) < 200]
            if not bad:
                break
    if f"SET:{BENCH[0]}" in bad:
        raise SystemExit("FATAL: no SET Index bars")
    now = datetime.now(ICT)
    today = now.date()
    use_today = now.strftime("%H:%M") >= CLOSE_HHMM
    log(f"Bangkok {now:%Y-%m-%d %H:%M}: {'using' if use_today else 'dropping'} today's bar")
    closes = {}
    for s, v in got.items():
        if isinstance(v, str):
            continue
        v = v[v.index.date <= today] if use_today else v[v.index.date < today]   # finished sessions only
        closes[s.split(":")[1]] = v["close"].astype(float)
    return pd.DataFrame(closes).sort_index(), bad


def build():
    px, bad = fetch()
    bench = px[BENCH[0]].dropna()
    last = bench.index[-1].date()
    age = (datetime.now(ICT).date() - last).days
    if age > 6:
        raise SystemExit(f"FATAL: newest SET Index close is {last} ({age} days old)")
    dates = [str(d.date()) for d in bench.index[-HISTORY:]]

    out = []
    for code, name, group in SECTORS:
        if code not in px:
            log(f"skip {code}: no data")
            continue
        s = px[code].reindex(bench.index)
        if s.iloc[-1:].isna().any():
            log(f"skip {code}: no close on {last}")       # e.g. a sector index that stopped publishing
            continue
        s = s.ffill()
        rs = 100 * s / bench
        ratio = zscore(rs)
        mom = zscore(ratio.diff(ROC))
        r, m = ratio.iloc[-HISTORY:], mom.iloc[-HISTORY:]
        pts = [[round(float(a), 3), round(float(b), 3)] if math.isfinite(a) and math.isfinite(b) else None
               for a, b in zip(r, m)]
        chg = [round((float(s.iloc[i]) / float(s.iloc[i - 1]) - 1) * 100, 2) for i in range(-HISTORY, 0)]
        out.append(dict(c=code, n=name, g=group, close=[round(float(v), 2) for v in s.iloc[-HISTORY:]],
                        chg=chg, p=pts))
        x, y = pts[-1] or (None, None)
        log(f"{code:8s} close {float(s.iloc[-1]):>10.2f}  ratio {x}  mom {y}")

    bchg = [round((float(bench.iloc[i]) / float(bench.iloc[i - 1]) - 1) * 100, 2) for i in range(-HISTORY, 0)]
    data = dict(dates=dates, bench=dict(c=BENCH[0], n=BENCH[1],
                                        close=[round(float(v), 2) for v in bench.iloc[-HISTORY:]], chg=bchg),
                sectors=out, window=WINDOW, roc=ROC, tail=DEFAULT_TAIL,
                built=datetime.now(ICT).strftime("%Y-%m-%d %H:%M"), missing=bad)
    return data


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else "_site"
    here = os.path.dirname(os.path.abspath(__file__))
    data = build()
    os.makedirs(outdir, exist_ok=True)
    tpl = open(os.path.join(here, "template.html"), encoding="utf-8").read()
    html = tpl.replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
    open(os.path.join(outdir, "index.html"), "w", encoding="utf-8").write(html)
    open(os.path.join(outdir, "stamp.txt"), "w").write(f"{data['dates'][-1]} built {data['built']}\n")
    log(f"OK: {len(data['sectors'])} sectors, as of {data['dates'][-1]}, built {data['built']} -> {outdir}")


if __name__ == "__main__":
    main()
