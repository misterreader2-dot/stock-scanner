"""
Real NSE data server for the Stock Zone Scanner.
Fetches real OHLC data via yfinance (free, no API key) for a list of
NSE stocks, computes demand/supply zones with a standard price-action
(fractal swing) method, and serves it as JSON for the HTML scanner.

Run:
    pip install -r requirements.txt
    python server.py

Then in stock-scanner.html, CONFIG.DATA_URL is already set to:
    http://127.0.0.1:5000/api/scan

NOTE on data accuracy:
- Daily/weekly/monthly/etc. candles come from Yahoo Finance's NSE feed
  (ticker.NS). This is generally accurate for end-of-day OHLC, but is
  NOT official exchange data and can lag by a few minutes to ~15-20
  minutes intraday, and occasionally has gaps for illiquid symbols.
- For a lower-latency or officially licensed feed, swap FETCH() below
  for a broker API (Zerodha Kite Connect, Upstox, Angel One) or a
  paid vendor (TrueData, Global Datafeeds) — the rest of this file
  (zone math, JSON shape) stays the same.
- The demand/supply zone algorithm here is a standard, publicly
  documented price-action technique (fractal swing highs/lows with a
  freshness/strength heuristic). It is NOT a reproduction of any
  specific commercial product's proprietary formula.
"""

import io
import csv
import time
import threading
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from flask import Flask, jsonify
from flask_cors import CORS

# Yahoo Finance's anti-bot system fingerprints the TLS/HTTP client, not just
# headers -- plain `requests` from a datacenter IP (Render, AWS, etc.) gets
# flagged and starts failing with 401 "Invalid Crumb" / 429 errors, even
# though the same code works fine on a home connection. curl_cffi's
# "impersonate" mode replicates a real Chrome TLS fingerprint, which fixes
# this in practice. We build one shared session and hand it to every
# yf.Ticker() call below instead of letting yfinance create its own.
try:
    from curl_cffi import requests as cffi_requests
    _HAS_CFFI = True
    print("Yahoo Finance session: using curl_cffi (Chrome TLS impersonation).")
except Exception as e:
    print(f"Yahoo Finance session: curl_cffi NOT available ({e}) -- falling back to plain "
          f"requests, which is far more likely to hit 401/429 'Invalid Crumb' errors on a "
          f"cloud host. Check that curl_cffi installed correctly (see requirements.txt).")
    _HAS_CFFI = False


def _new_yf_session():
    if _HAS_CFFI:
        return cffi_requests.Session(impersonate="chrome")
    return requests.Session()


_YF_SESSION = _new_yf_session()
_yf_session_lock = threading.Lock()


def reset_yf_session():
    """Throw away the current Yahoo Finance session (cookies + crumb) and
    start a fresh one. Called after a 401/429/Crumb error, since those mean
    the shared session itself -- not just one request -- is stuck."""
    global _YF_SESSION
    with _yf_session_lock:
        _YF_SESSION = _new_yf_session()

app = Flask(__name__, static_folder=".", static_url_path="")
CORS(app)

# Fallback list -- used whenever the live Nifty 500 CSV can't be fetched.
# In practice this means "whenever running on a cloud host": NSE's site
# blocks requests from most cloud/datacenter IP ranges outright (not a
# headers problem), so this ~190-symbol list of well-known NSE large/mid
# caps across many sectors is what actually ends up running most of the
# time. It is NOT a copy of the official Nifty 500 index (that list
# changes periodically and NSE is the only authoritative source for it)
# -- just a broad, genuine set of real NSE tickers. Edit freely.
FALLBACK_SYMBOLS = [
    "360ONE","ABB","ACC","ACMESOLAR","AIAENG","APLAPOLLO","AUBANK","AWL","AADHARHFC",
    "AARTIIND","AAVAS","ABBOTINDIA","ACE","ACUTAAS","ADANIENSOL","ADANIENT","ADANIGREEN",
    "ADANIPORTS","ADANIPOWER","ATGL","ABCAPITAL","ABREL","ABSLAMC","CPPLUS","AEGISLOG",
    "AEGISVOPAK","AETHER","AFCONS","AFFLE","AJANTPHARM","ALKEM","ABDL","ARE&M","AMBER",
    "AMBUJACEM","ANANDRATHI","ANANTRAJ","ANGELONE","ANTHEM","ANURAS","APARINDS","APOLLOHOSP",
    "APOLLOTYRE","APTUS","ASAHIINDIA","ASHOKLEY","ASIANPAINT","ASTERDM","ASTRAL","ATHERENERG",
    "ATUL","AUROPHARMA","AIIL","AVANTIFEED","DMART","AXISBANK","AZAD","BEML","BLS","BSE",
    "BAGMANE","BAJAJ-AUTO","BAJFINANCE","BAJAJFINSV","BAJAJHLDNG","BAJAJHFL","BALKRISIND",
    "BALRAMCHIN","BANDHANBNK","BANKBARODA","BANKINDIA","MAHABANK","BATAINDIA","BELRISE",
    "BERGEPAINT","BHARATCOAL","BDL","BEL","BHARATFORG","BHEL","BPCL","BHARTIARTL","BHARTIHEXA",
    "GROWW","BIOCON","BSOFT","BBOX","BLUESTARCO","BOSCHLTD","FIRSTCRY","BRIGADE","BRITANNIA",
    "BIRET","CCL","CESC","CGPOWER","CIEINDIA","CRISIL","CANFINHOME","CANBK","CANHLIFE",
    "CAPLIPOINT","CGCL","CARBORUNIV","CARTRADE","CASTROLIND","CEATLTD","CEMPRO","CENTRALBK",
    "CDSL","CMPDI","CHAMBLFERT","CHENNPETRO","CHOICEIN","CHOLAHLDNG","CHOLAFIN","CIPLA","CUB",
    "CLEANMAX","CLEAN","COALINDIA","COCHINSHIP","COFORGE","COHANCE","COLPAL","CAMS",
    "CONCORDBIO","CONCOR","COROMANDEL","CRAFTSMAN","CREDITACC","CROMPTON","CUMMINSIND","CUPID",
    "CYIENT","DLF","DOMS","DABUR","DALBHARAT","DATAPATTNS","DEEPAKFERT","DEEPAKNTR",
    "DELHIVERY","DEVYANI","DIVISLAB","DIXON","LALPATHLAB","DRREDDY","EIDPARRY","EIHOTEL",
    "EMBASSY","EICHERMOT","ELECON","ELGIEQUIP","EMAMILTD","EMCURE","EMMVEE","ENDURANCE",
    "ENGINERSIN","ESCORTS","ETERNAL","EXIDEIND","NYKAA","FEDERALBNK","FACT","FINCABLES","FSL",
    "FIVESTAR","FORCEMOT","FORTIS","FRACTAL","GAIL","GVT&D","GMRAIRPORT","GABRIEL","GALLANTT",
    "GRSE","GICRE","GILLETTE","GLAND","GLAXO","GLENMARK","MEDANTA","GPIL","GODFRYPHLP",
    "GODREJCP","GODREJIND","GODREJPROP","GRANULES","GRAPHITE","GRASIM","GRAVITA","GESHIP",
    "FLUOROCHEM","GMDCLTD","HBLENGINE","HCLTECH","HDBFS","HDFCAMC","HDFCBANK","HDFCLIFE",
    "HEGAM","HFCL","HAVELLS","HEROMOTOCO","HEXT","HSCL","HINDALCO","HAL","HINDCOPPER",
    "HINDPETRO","HINDUNILVR","HINDZINC","POWERINDIA","HOMEFIRST","HONASA","HONAUT","HUDCO",
    "HYUNDAI","ICICIBANK","ICICILIFE","ICICIGI","ICICIAMC","IDBI","IDFCFIRSTB","IFCI","IIFL",
    "INOXINDIA","IRB","IRCON","ITCHOTELS","ITC","ITI","INDIACEM","INDIAMART","INDIANB","IEX",
    "INDHOTEL","IOC","IOB","IRCTC","IRFC","IREDA","IGL","INDUSTOWER","INDUSINDBK","NAUKRI",
    "INFY","INOXWIND","INTELLECT","INDIGO","IGIL","IKS","IPCALAB","JKCEMENT","JBMA","JKTYRE",
    "JMFINANCIL","JSWCEMENT","JSWENERGY","JSWINFRA","JSWSTEEL","JAINREC","JPPOWER","J&KBANK",
    "JINDALSAW","JSL","JINDALSTEL","JIOFIN","JUBLFOOD","JUBLINGREA","JWL","JYOTICNC","KPRMILL",
    "KEI","KPITTECH","KSB","KAJARIACER","KPIL","KALYANKJIL","KARURVYSYA","KAYNES","KEC",
    "KFINTECH","KIRLOSBROS","KIRLOSENG","KOTAKBANK","KIMS","LTF","LTTS","LGEINDIA","LICHSGFIN",
    "LTFOODS","LTM","LT","LAURUSLABS","LEMONTREE","LENSKART","LICI","LINDEINDIA","LLOYDSME",
    "LODHA","LUPIN","MMTC","MRF","MTARTECH","MGL","M&MFIN","M&M","MANAPPURAM","MRPL","MANKIND",
    "MARICO","MARUTI","MFSL","MAXHEALTH","MAZDOCK","MEESHO","MINDACORP","MSUMI","MOTILALOFS",
    "MPHASIS","MCX","MUTHOOTFIN","NATCOPHARM","NBCC","NCC","NHPC","NLCINDIA","NMDC","NSLNISP",
    "NTPCGREEN","NTPC","NH","NATIONALUM","NAVA","NAVINFLUOR","NESTLEIND","NETWEB","NEULANDLAB",
    "NAM-INDIA","NUVAMA","NUVOCO","OBEROIRLTY","ONGC","OIL","OLAELEC","OLECTRA","PAYTM",
    "ONESOURCE","OFSS","POLICYBZR","PCBL","PGEL","PIIND","PNBHOUSING","PTCIL","PVRINOX",
    "PAGEIND","PARADEEP","PATANJALI","PERSISTENT","PETRONET","PHOENIXLTD","PWL","PIDILITIND",
    "PINELABS","PIRAMALFIN","PPLPHARMA","POLYMED","POLYCAB","POONAWALLA","PFC","POWERGRID",
    "PREMIERENE","PRESTIGE","PFOCUS","PRIVISCL","PNB","RRKABEL","RBLBANK","RECLTD","RHIM",
    "RITES","RADICO","RVNL","RAILTEL","RAINBOW","RKFORGE","REDINGTON","RELIANCE","RPOWER",
    "RUBICON","SBICARD","SBILIFE","SJVN","SHRIPISTON","SRF","SAGILITY","SAILIFE","SAMMAANCAP",
    "MOTHERSON","SANSERA","SARDAEN","SCHAEFFLER","SCHNEIDER","SCI","SHREECEM","SHRIRAMFIN",
    "SHYAMMETL","ENRIN","SIEMENS","SIGNATURE","SOBHA","SOLARINDS","SONACOMS","STARHEALTH",
    "SBIN","SAIL","STLTECH","SUMICHEM","SUNPHARMA","SUNTV","SUNDARMFIN","SUPREMEIND","SUZLON",
    "SWANCORP","SWIGGY","SYNGENE","SYRMA","TBOTEK","TDPOWERSYS","TVSMOTOR","TATACAP",
    "TATACHEM","TATACOMM","TCS","TATACONSUM","TATAELXSI","TATAINVEST","TMCV","TMPV",
    "TATAPOWER","TATASTEEL","TATATECH","TTML","TECHM","TECHNOE","TEGA","TEJASNET","TENNIND",
    "THANGAMAYL","NIACL","RAMCOCEM","THERMAX","TIMKEN","TITAGARH","TITAN","TORNTPHARM",
    "TORNTPOWER","TARIL","TRENT","TRIDENT","TRITURBINE","TIINDIA","UCOBANK","UNOMINDA","UPL",
    "UTIAMC","ULTRACEMCO","UNIONBANK","UBL","UNITDSPR","URBANCO","USHAMART","VTL","VBL","VAML",
    "VISL","VEDL","VOGL","VEDPOWER","VIJAYA","VMM","IDEA","VOLTAS","WAAREEENER","WELCORP",
    "WELSPUNLIV","WHIRLPOOL","WIPRO","WOCKPHARMA","YESBANK","ZFCVINDIA","ZEEL","ZENTEC",
    "ZENSARTECH","ZYDUSLIFE","ZYDUSWELL","ECLERX",
]

# Best-effort index membership, for the Index filter in the UI. NSE's own
# per-index lists are blocked from cloud hosts the same way the Nifty 500
# CSV is (see fetch_nifty500_symbols below), so this is hand-curated from
# general knowledge, NOT fetched live. Confidence is high for Bank/Auto/
# FMCG/IT/Pharma/Metal/Realty/Energy; lower for Media/MNC/Service Sector/
# Infra, whose exact official membership changes more often and is less
# widely known. Edit this freely -- it's just Python lists.
INDEX_MEMBERSHIP = {
    "NIFTY50": [
        "RELIANCE","TCS","HDFCBANK","ICICIBANK","INFY","HINDUNILVR","ITC","SBIN",
        "BHARTIARTL","BAJFINANCE","KOTAKBANK","LT","AXISBANK","ASIANPAINT","MARUTI",
        "SUNPHARMA","TITAN","ULTRACEMCO","NESTLEIND","WIPRO","ONGC","NTPC","POWERGRID",
        "M&M","TATASTEEL","ADANIENT","ADANIPORTS","JSWSTEEL","HCLTECH","TECHM",
        "BAJAJFINSV","DRREDDY","CIPLA","GRASIM","HINDALCO","DIVISLAB","EICHERMOT",
        "BRITANNIA","APOLLOHOSP","BPCL","COALINDIA","HEROMOTOCO","INDUSINDBK",
        "SBILIFE","HDFCLIFE","UPL","BAJAJ-AUTO","TATACONSUM","SHRIRAMFIN","TRENT",
    ],
    "NIFTYBANK": [
        "HDFCBANK","ICICIBANK","KOTAKBANK","AXISBANK","SBIN","INDUSINDBK",
        "BANKBARODA","PNB","FEDERALBNK","IDFCFIRSTB","AUBANK","CANBK",
    ],
    "NIFTYPVTBANK": [
        "HDFCBANK","ICICIBANK","KOTAKBANK","AXISBANK","INDUSINDBK","IDFCFIRSTB",
        "FEDERALBNK","AUBANK","RBLBANK",
    ],
    "NIFTYAUTO": [
        "MARUTI","M&M","BAJAJ-AUTO","EICHERMOT","HEROMOTOCO","BOSCHLTD",
        "APOLLOTYRE","MOTHERSON",
    ],
    "NIFTYFMCG": [
        "HINDUNILVR","ITC","NESTLEIND","BRITANNIA","DABUR","GODREJCP","MARICO",
        "COLPAL","TATACONSUM","UBL","VBL","EMAMILTD","PGHH","RADICO","BALRAMCHIN",
    ],
    "NIFTYENERGY": [
        "RELIANCE","ONGC","NTPC","POWERGRID","BPCL","IOC","GAIL","COALINDIA",
        "TATAPOWER","ADANIGREEN","ADANIPOWER","ADANIENSOL","HINDPETRO","PETRONET",
    ],
    "NIFTYINFRA": [
        "LT","ADANIPORTS","POWERGRID","NTPC","ULTRACEMCO","GRASIM","BHARTIARTL",
        "GMRAIRPORT","CONCOR","IRB","SIEMENS","ABB","RVNL",
    ],
    "NIFTYIT": [
        "TCS","INFY","HCLTECH","WIPRO","TECHM","LTM","MPHASIS","PERSISTENT",
        "COFORGE","LTTS",
    ],
    "NIFTYMEDIA": [
        "ETERNAL","PVRINOX","NAZARA",  # NSE's media index has few large-cap
        # constituents and its composition changes often; this is a thin,
        # low-confidence list -- verify against NSE if this matters to you.
    ],
    "NIFTYMETAL": [
        "TATASTEEL","JSWSTEEL","HINDALCO","VEDL","JINDALSTEL","SAIL","NMDC",
        "NATIONALUM","HINDZINC","HINDCOPPER","APLAPOLLO",
    ],
    "NIFTYMNC": [
        "NESTLEIND","HINDUNILVR","SIEMENS","ABB","BOSCHLTD","COLPAL","PGHH",
        "GILLETTE","AMBUJACEM","CYIENT",
    ],
    "NIFTYPHARMA": [
        "SUNPHARMA","DRREDDY","CIPLA","DIVISLAB","LUPIN","AUROPHARMA","ALKEM",
        "TORNTPHARM","ZYDUSLIFE","BIOCON","GLENMARK","LAURUSLABS","ABBOTINDIA",
        "IPCALAB","GRANULES",
    ],
    "NIFTYREALTY": [
        "DLF","GODREJPROP","OBEROIRLTY","PRESTIGE","BRIGADE","SOBHA","PHOENIXLTD",
        "LODHA",
    ],
    "NIFTYSERVSEC": [
        "BHARTIARTL","HDFCBANK","ICICIBANK","TCS","INFY","SBIN","KOTAKBANK",
        "AXISBANK","LT","BAJFINANCE","ADANIPORTS","INDUSINDBK","HCLTECH",
    ],
}
# NIFTY100/200/500 are treated as "the N biggest names in our universe" --
# an approximation, since this whole fallback list is itself only ~225
# names (not the real, NSE-only-sourced membership of those indices).
INDEX_MEMBERSHIP["NIFTY100"] = FALLBACK_SYMBOLS[:100]
INDEX_MEMBERSHIP["NIFTY200"] = FALLBACK_SYMBOLS[:200]
INDEX_MEMBERSHIP["NIFTY500"] = list(FALLBACK_SYMBOLS)

SYMBOL_INDICES = {}
for _idx, _syms in INDEX_MEMBERSHIP.items():
    for _s in _syms:
        SYMBOL_INDICES.setdefault(_s, set()).add(_idx)

NIFTY500_URL = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"


def fetch_nifty500_symbols():
    """Pull the current official Nifty 500 constituent list from NSE.
    Returns None on any failure (caller falls back to FALLBACK_SYMBOLS).
    NSE's site blocks bare requests (no browser-like headers/cookies), so
    we first visit the homepage with a session to pick up cookies, then
    request the CSV with a matching Referer -- same as a real browser."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    try:
        s = requests.Session()
        s.headers.update(headers)
        s.get("https://www.nseindia.com", timeout=15)       # picks up cookies
        s.get("https://www.nseindia.com/market-data/live-equity-market", timeout=15)
        r = s.get(NIFTY500_URL, headers={"Referer": "https://www.nseindia.com/"}, timeout=15)
        r.raise_for_status()
        reader = csv.DictReader(io.StringIO(r.text))
        syms = [row["Symbol"].strip() for row in reader if row.get("Symbol", "").strip()]
        if len(syms) >= 400:
            print(f"Loaded {len(syms)} symbols from NSE's official Nifty 500 list.")
            return syms
        print(f"NSE list only had {len(syms)} rows -- looks wrong, using fallback.")
    except Exception as e:
        print(f"Could not fetch Nifty 500 list from NSE ({e}); using built-in fallback list.")
    return None


SYMBOLS = fetch_nifty500_symbols() or FALLBACK_SYMBOLS
IS_FULL_NIFTY500 = len(SYMBOLS) >= 400

TF_RESAMPLE = {
    "D": None,     # use raw daily candles
    "W": "W",
    "M": "ME",
    "Q": "QE",
    "H": "2QE",    # half-yearly
    "Y": "YE",
}

_cache = {"ts": 0, "data": []}
_lock = threading.Lock()
_hist_cache = {}       # symbol -> full OHLC DataFrame, kept across refreshes
_hist_lock = threading.Lock()
# 500 symbols is a lot of requests -- refresh less often than a 50-symbol
# list to avoid hammering Yahoo Finance (which can start rate-limiting).
# Kept deliberately conservative: a shorter interval means more requests
# per minute to Yahoo from this one (often shared, free-tier) cloud IP,
# which is exactly what triggers the 401/429 "Invalid Crumb" rate-limit.
REFRESH_SECONDS = 300


def resample_ohlc(df, rule):
    if rule is None:
        return df
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    out = df.resample(rule).agg(agg).dropna()
    return out


def find_zone(df, kind, min_bars=6):
    """Fractal swing-based demand/supply zone, most recent qualifying pivot."""
    highs = df["High"].values
    lows = df["Low"].values
    opens = df["Open"].values
    closes = df["Close"].values
    n = len(df)
    if n < min_bars:
        return None
    for i in range(n - 3, 1, -1):
        if kind == "demand":
            if lows[i] <= lows[i - 1] and lows[i] <= lows[i - 2] and lows[i] <= lows[i + 1] and lows[i] <= lows[i + 2]:
                lo = float(lows[i]); hi = float(max(opens[i], closes[i]))
                if hi <= lo:
                    continue
                touched_after = np.any((lows[i + 1:] <= hi) & (highs[i + 1:] >= lo))
                run = 0
                for j in range(i + 1, n):
                    if closes[j] >= closes[j - 1]:
                        run += 1
                    else:
                        break
                return {
                    "lo": round(lo, 2), "hi": round(hi, 2),
                    "fresh": bool(not touched_after),
                    "str": int(min(5, max(1, run))),
                    "rr": round(float(min(5, max(1, (df["High"].max() - df["Low"].min()) / (hi - lo + 1e-9) / 8))), 1),
                }
        else:
            if highs[i] >= highs[i - 1] and highs[i] >= highs[i - 2] and highs[i] >= highs[i + 1] and highs[i] >= highs[i + 2]:
                hi = float(highs[i]); lo = float(min(opens[i], closes[i]))
                if hi <= lo:
                    continue
                touched_after = np.any((lows[i + 1:] <= hi) & (highs[i + 1:] >= lo))
                run = 0
                for j in range(i + 1, n):
                    if closes[j] <= closes[j - 1]:
                        run += 1
                    else:
                        break
                return {
                    "lo": round(lo, 2), "hi": round(hi, 2),
                    "fresh": bool(not touched_after),
                    "str": int(min(5, max(1, run))),
                    "rr": round(float(min(5, max(1, (df["High"].max() - df["Low"].min()) / (hi - lo + 1e-9) / 8))), 1),
                }
    return None


def build_stock(symbol, daily):
    if daily is None or daily.empty or len(daily) < 30:
        return None
    indices = sorted(SYMBOL_INDICES.get(symbol, []))
    sector = indices[0] if indices else "NSE"
    zones = {}
    for k, rule in TF_RESAMPLE.items():
        d = resample_ohlc(daily, rule)
        if len(d) < 6:
            continue
        dem = find_zone(d, "demand")
        sup = find_zone(d, "supply")
        if dem and sup:
            zones[k] = {"demand": dem, "supply": sup}
    if "D" not in zones:
        return None
    last = daily.iloc[-1]
    prev = daily.iloc[-2] if len(daily) > 1 else last
    vol_avg = daily["Volume"].iloc[-21:-1].mean() if len(daily) > 21 else daily["Volume"].mean()
    vol_ratio = float(last["Volume"] / vol_avg) if vol_avg else 1.0
    hist = daily["Close"].iloc[-30:].tolist()
    return {
        "symbol": symbol,
        "name": symbol,
        "sector": sector,
        "indices": indices,
        "ltp": round(float(last["Close"]), 2),
        "prev": round(float(prev["Close"]), 2),
        "volRatio": round(vol_ratio, 2),
        "zones": zones,
        "hist": [round(float(x), 2) for x in hist],
    }


# ---------------------------------------------------------------------------
# Angel One SmartAPI data source (used automatically when its credentials are
# set as environment variables; otherwise the Yahoo Finance path below is used).
# Required env vars: ANGEL_API_KEY, ANGEL_CLIENT_ID, ANGEL_PIN, ANGEL_TOTP_SECRET
# ---------------------------------------------------------------------------
import os
import json

ANGEL_API_KEY = os.environ.get("ANGEL_API_KEY", "").strip()
ANGEL_CLIENT_ID = os.environ.get("ANGEL_CLIENT_ID", "").strip()
ANGEL_PIN = os.environ.get("ANGEL_PIN", "").strip()
ANGEL_TOTP_SECRET = os.environ.get("ANGEL_TOTP_SECRET", "").strip()
ANGEL_ENABLED = bool(ANGEL_API_KEY and ANGEL_CLIENT_ID and ANGEL_PIN and ANGEL_TOTP_SECRET)
ANGEL_SCRIP_URL = "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
ANGEL_CALL_GAP = 0.4          # seconds between historical calls (limit is ~3/sec)
ANGEL_CHUNK_DAYS = 1800       # ONE_DAY candles: max 2000 days per request

_angel = {"obj": None}
_angel_tokens = {}            # symbol -> NSE token
_angel_lock = threading.Lock()


def angel_login():
    """(Re)create the SmartAPI session. Returns True on success."""
    try:
        import pyotp
        from SmartApi import SmartConnect
        obj = SmartConnect(api_key=ANGEL_API_KEY)
        totp = pyotp.TOTP(ANGEL_TOTP_SECRET).now()
        res = obj.generateSession(ANGEL_CLIENT_ID, ANGEL_PIN, totp)
        if not res or not res.get("status"):
            print(f"Angel One login FAILED: {res}")
            return False
        _angel["obj"] = obj
        print("Angel One login OK.")
        return True
    except Exception as e:
        print(f"Angel One login error: {e}")
        return False


def angel_load_tokens():
    """Map our NSE symbols to Angel One instrument tokens (cash segment, -EQ)."""
    if _angel_tokens:
        return
    try:
        r = requests.get(ANGEL_SCRIP_URL, timeout=60)
        r.raise_for_status()
        eq = {}
        for row in r.json():
            if row.get("exch_seg") == "NSE" and str(row.get("symbol", "")).endswith("-EQ"):
                eq[row["symbol"][:-3]] = row["token"]
        for s in SYMBOLS:
            if s in eq:
                _angel_tokens[s] = eq[s]
        print(f"Angel One: mapped {len(_angel_tokens)}/{len(SYMBOLS)} symbols to tokens.")
    except Exception as e:
        print(f"Angel One: could not load instrument list: {e}")


def _angel_candles(token, start, end):
    obj = _angel["obj"]
    res = obj.getCandleData({
        "exchange": "NSE", "symboltoken": token, "interval": "ONE_DAY",
        "fromdate": start.strftime("%Y-%m-%d 09:15"),
        "todate": end.strftime("%Y-%m-%d 15:30"),
    })
    if not res or not res.get("status"):
        raise RuntimeError(str(res))
    return res.get("data") or []


def angel_fetch_one(symbol, tries=2):
    from datetime import timedelta
    token = _angel_tokens.get(symbol)
    with _hist_lock:
        cached = _hist_cache.get(symbol)
    if not token:
        return cached
    end = datetime.now()
    start = end - timedelta(days=(10 if cached is None else 7) * (365 if cached is None else 1))
    rows, last_err = [], None
    for attempt in range(tries):
        try:
            rows = []
            cur = start
            while cur < end:
                nxt = min(cur + timedelta(days=ANGEL_CHUNK_DAYS), end)
                with _angel_lock:
                    rows += _angel_candles(token, cur, nxt)
                    time.sleep(ANGEL_CALL_GAP)
                cur = nxt + timedelta(days=1)
            last_err = None
            break
        except Exception as e:
            last_err = e
            msg = str(e)
            if "AG8001" in msg or "AG8002" in msg or "Invalid Token" in msg:
                angel_login()
            time.sleep(1 + attempt)
    if last_err is not None or not rows:
        if last_err:
            print(f"  {symbol}: Angel One fetch failed -> {last_err}")
        return cached
    df = pd.DataFrame(rows, columns=["ts", "Open", "High", "Low", "Close", "Volume"])
    df.index = pd.to_datetime(df["ts"].str[:10])
    df = df[["Open", "High", "Low", "Close", "Volume"]].astype(float).dropna()
    if cached is not None:
        df = pd.concat([cached, df])
    df = df[~df.index.duplicated(keep="last")].sort_index()
    with _hist_lock:
        _hist_cache[symbol] = df
    return df



def fetch_one(symbol, tries=2):
    """Per-symbol fetch via Ticker.history() -- more resilient than a single
    bulk yf.download() call, which fails entirely if one symbol errors.
    Uses an in-memory cache: the full 10y history is downloaded once, and
    later calls only pull the last few days and merge them in. This keeps
    a 500-symbol refresh fast and avoids hammering Yahoo every cycle."""
    if ANGEL_ENABLED:
        return angel_fetch_one(symbol)
    t = symbol + ".NS"
    with _hist_lock:
        cached = _hist_cache.get(symbol)
    period = "10y" if cached is None else "5d"
    last_err = None
    for attempt in range(tries):
        try:
            df = yf.Ticker(t, session=_YF_SESSION).history(period=period, interval="1d", auto_adjust=False)
            if df is not None and not df.empty:
                df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
                if df.index.tz is not None:
                    df.index = df.index.tz_localize(None)
                if cached is not None:
                    df = pd.concat([cached, df])
                    df = df[~df.index.duplicated(keep="last")].sort_index()
                with _hist_lock:
                    _hist_cache[symbol] = df
                return df
        except Exception as e:
            last_err = e
            msg = str(e)
            # Yahoo's crumb/cookie endpoint rate-limits a shared cloud IP
            # that hits it too often. A fresh session (new cookies, a
            # re-negotiated crumb) is only worth forcing on the LAST retry
            # for this symbol -- doing it on every attempt means every
            # retry re-triggers Yahoo's crumb handshake too, which is
            # itself a request and can make an active rate-limit worse
            # instead of better. Backing off for longer, with few retries,
            # is gentler on a shared IP that may already be flagged.
            if "429" in msg or "Crumb" in msg or "401" in msg:
                if attempt == tries - 2:  # about to make our last attempt
                    reset_yf_session()
                time.sleep(8 + attempt * 10)
            else:
                time.sleep(0.5)
    if cached is not None:
        return cached  # network hiccup on a refresh -- keep serving last known data
    if last_err:
        print(f"  {symbol}: failed after {tries} tries -> {last_err}")
    return None


def refresh_cache():
    from concurrent.futures import ThreadPoolExecutor, as_completed
    out = []
    ok, fail = 0, 0
    done = 0
    first_run = not _hist_cache
    note = " (first run downloads full history, can take a few minutes for 500 stocks)" if first_run else ""
    print(f"Fetching {len(SYMBOLS)} symbols from Yahoo Finance...{note}")
    # Do one request alone first, so the crumb/cookie handshake with Yahoo
    # happens once before many threads hit it at the same time -- a burst
    # of simultaneous crumb requests from one (often shared, on free cloud
    # hosts) IP is what triggers the 429/"Invalid Crumb" errors.
    if ANGEL_ENABLED:
        print("Data source: Angel One SmartAPI")
        if not angel_login():
            print("  -> Angel One login failed; check ANGEL_* environment variables.")
            return
        angel_load_tokens()
        workers = 1   # Angel One historical API allows ~3 requests/sec
    else:
        print("Data source: Yahoo Finance (set ANGEL_* env vars to use Angel One instead)")
        if SYMBOLS:
            fetch_one(SYMBOLS[0], tries=3)
        workers = 2
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch_one, s): s for s in SYMBOLS}
        for fut in as_completed(futs):
            s = futs[fut]
            done += 1
            df = fut.result()
            if df is None or df.empty:
                fail += 1
            else:
                rec = build_stock(s, df)
                if rec:
                    out.append(rec); ok += 1
                else:
                    fail += 1
            if done % 25 == 0 or done == len(SYMBOLS):
                print(f"  ...{done}/{len(SYMBOLS)} done ({ok} ok, {fail} failed)")
                # First load only: publish partial results as they arrive so the
                # page fills up gradually instead of showing 0 stocks for the
                # whole 500-symbol download. Later refreshes keep serving the
                # previous full data until the new pass is complete.
                if first_run and out:
                    with _lock:
                        _cache["data"] = list(out)
                        _cache["ts"] = time.time()
    with _lock:
        _cache["data"] = out
        _cache["ts"] = time.time()
    print(f"[{datetime.now(timezone.utc).isoformat()}] refreshed: {ok} ok, {fail} failed, {len(out)} total")
    if ok == 0:
        print("  -> ALL symbols failed. This usually means either:")
        print("     1) no internet access from this machine/terminal, or")
        print("     2) Yahoo Finance is blocking requests from here right now.")
        print("     Try: pip install -U yfinance   (older versions break often)")


def background_loop():
    while True:
        refresh_cache()
        time.sleep(REFRESH_SECONDS)


@app.route("/api/scan")
def api_scan():
    with _lock:
        data = list(_cache["data"])
        ts = _cache["ts"]
    return jsonify({"stocks": data, "asOf": ts})


@app.route("/")
def scanner_page():
    """Serve the scanner's HTML page itself, so one single Render URL
    works from any device (phone, tablet, PC) with no local server needed."""
    return app.send_static_file("stock-scanner.html")


@app.route("/health")
def health():
    with _lock:
        n = len(_cache["data"])
    return jsonify({"status": "ok", "stocks_loaded": n})


# Start the background fetch loop as soon as this module loads -- this runs
# under `python server.py` (local) AND under gunicorn (cloud hosting), since
# gunicorn imports this file rather than running the __main__ block below.
# Binding to the port happens immediately; data populates in the background,
# so a host's health check doesn't time out waiting for the first 500-symbol
# fetch to finish (which can take a few minutes).
threading.Thread(target=background_loop, daemon=True).start()

if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
