"""SET sector Relative Rotation Graph, daily, from TradingView.

Each SET sector index (SET:AGRI, SET:BANK, ...) is scored against the SET Index
(SET:SET) on daily closes:

    RS          = sector / SET
    RS-Ratio    = 100 * SMA(RS, FAST) / SMA(RS, SLOW)          FAST 10, SLOW 30
    RS-Momentum = 100 * RS-Ratio / SMA(RS-Ratio, MOM)          MOM 9

Derived 2026-12-22 from two consecutive Bloomberg RRG screenshots (18 and 21 Dec 2026): all 19
sectors agree on both axes to about 0.01, the reading precision of the pictures.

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
FAST, SLOW, MOM = 10, 30, 9            # moving averages, sessions (see the docstring)
HISTORY = 130                          # sessions kept for the date slider
WEEK, MONTH = pd.DateOffset(days=7), pd.DateOffset(months=1)   # look-back of the 1W % / 1M % columns
DEFAULT_TAIL = 1                       # earlier sessions drawn behind the head; Bloomberg's "2" = head + 1

# code, name as shown, group. "main" = the 19 sectors on the Bloomberg chart.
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
    ("PROP", "Property Development", "main"),
    ("PF_REIT", "Property Fund & REITs", "other"),
    ("MEDIA", "Media & Publishing", "main"),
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


def rrg(rs):
    """RS-Ratio and RS-Momentum of a relative-strength series."""
    ratio = 100 * rs.rolling(FAST).mean() / rs.rolling(SLOW).mean()
    return ratio, 100 * ratio / ratio.rolling(MOM).mean()


def pct(s, back):
    """% change of each of the last HISTORY closes from the close `back` earlier (calendar offset;
    a non-trading day falls back to the last close before it)."""
    out = []
    for d in s.index[-HISTORY:]:
        old = s.asof(d - back)
        v = (float(s[d]) / float(old) - 1) * 100
        out.append(round(v, 2) if math.isfinite(v) else None)
    return out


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
        ratio, mom = rrg(rs)
        r, m = ratio.iloc[-HISTORY:], mom.iloc[-HISTORY:]
        pts = [[round(float(a), 3), round(float(b), 3)] if math.isfinite(a) and math.isfinite(b) else None
               for a, b in zip(r, m)]
        chg = [round((float(s.iloc[i]) / float(s.iloc[i - 1]) - 1) * 100, 2) for i in range(-HISTORY, 0)]
        out.append(dict(c=code, n=name, g=group, close=[round(float(v), 2) for v in s.iloc[-HISTORY:]],
                        chg=chg, w1=pct(s, WEEK), m1=pct(s, MONTH), p=pts))
        x, y = pts[-1] or (None, None)
        log(f"{code:8s} close {float(s.iloc[-1]):>10.2f}  ratio {x}  mom {y}")

    bchg = [round((float(bench.iloc[i]) / float(bench.iloc[i - 1]) - 1) * 100, 2) for i in range(-HISTORY, 0)]
    data = dict(dates=dates, bench=dict(c=BENCH[0], n=BENCH[1],
                                        close=[round(float(v), 2) for v in bench.iloc[-HISTORY:]], chg=bchg,
                                        w1=pct(bench, WEEK), m1=pct(bench, MONTH)),
                sectors=out, fast=FAST, slow=SLOW, mom=MOM, tail=DEFAULT_TAIL,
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
