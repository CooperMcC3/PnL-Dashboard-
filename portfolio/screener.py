import yfinance as yf

INVESTMENT_STRATEGIES = ["Balanced", "Growth", "Value", "Defensive", "Momentum", "Income"]

INVESTMENT_DESCRIPTIONS = {
    "Balanced": "Broad market exposure across sectors — no particular style bias.",
    "Growth": "High-growth companies with strong earnings and revenue expansion.",
    "Value": "Undervalued companies trading at low price-to-earnings multiples.",
    "Defensive": "Low-beta, stable-earnings companies that hold up during downturns.",
    "Momentum": "Stocks with the strongest recent 52-week price performance.",
    "Income": "High dividend yield stocks for income generation.",
}

# Curated fallback lists used when the screener returns nothing
FALLBACK_TICKERS = {
    "Balanced": ["AAPL", "MSFT", "AMZN", "JPM", "JNJ", "PG", "XOM", "HD", "KO", "NEE",
                 "UNH", "V", "MA", "COST", "ABBV", "MRK", "CVX", "LLY", "BAC", "WMT"],
    "Growth":   ["NVDA", "META", "AMZN", "TSLA", "NFLX", "CRM", "PANW", "ADBE", "MELI",
                 "SHOP", "SNOW", "DDOG", "CRWD", "NET", "AXON", "CELH", "ARM", "PLTR", "TTD", "HUBS"],
    "Value":    ["BRK-B", "JPM", "BAC", "MRK", "PFE", "C", "T", "VZ", "F", "GM",
                 "CVS", "WBA", "INTC", "PARA", "OXY", "APA", "MOS", "FMC", "BWA", "AIZ"],
    "Defensive":["JNJ", "PG", "KO", "WMT", "MCD", "CL", "AEP", "NEE", "D", "SO",
                 "DUK", "EXC", "XEL", "ED", "WEC", "ES", "PEP", "GIS", "K", "CPB"],
    "Momentum": ["NVDA", "META", "MSFT", "AAPL", "AVGO", "LLY", "GE", "CAT", "UBER",
                 "ARM", "AXON", "VST", "CEG", "SMCI", "DELL", "ETN", "PWR", "MLM", "FIX", "ANET"],
    "Income":   ["T", "VZ", "MO", "O", "KMI", "PM", "BMY", "CVX", "XOM", "ABBV",
                 "EPD", "MPC", "VLO", "PXD", "OKE", "ET", "WPC", "MAIN", "ARCC", "IIPR"],
}

# Field names used by Yahoo Finance screener
_SCREENER_BODIES = {
    "Balanced": {
        "sortField": "marketcap",
        "sortType": "desc",
        "query": {
            "operator": "AND",
            "operands": [
                {"operator": "gt", "operands": ["marketcap", 10_000_000_000]},
                {"operator": "eq", "operands": ["region", "us"]},
            ],
        },
    },
    "Growth": {
        "sortField": "revenuegrowth",
        "sortType": "desc",
        "query": {
            "operator": "AND",
            "operands": [
                {"operator": "gt", "operands": ["revenuegrowth", 0.10]},
                {"operator": "gt", "operands": ["marketcap", 1_000_000_000]},
                {"operator": "eq", "operands": ["region", "us"]},
            ],
        },
    },
    "Value": {
        "sortField": "peratio.lasttwelvemonths",
        "sortType": "asc",
        "query": {
            "operator": "AND",
            "operands": [
                {"operator": "btwn", "operands": ["peratio.lasttwelvemonths", 5, 20]},
                {"operator": "gt", "operands": ["marketcap", 5_000_000_000]},
                {"operator": "eq", "operands": ["region", "us"]},
            ],
        },
    },
    "Defensive": {
        "sortField": "beta",
        "sortType": "asc",
        "query": {
            "operator": "AND",
            "operands": [
                {"operator": "lt", "operands": ["beta", 0.8]},
                {"operator": "gt", "operands": ["marketcap", 5_000_000_000]},
                {"operator": "eq", "operands": ["region", "us"]},
            ],
        },
    },
    "Momentum": {
        "sortField": "fiftytwowkpricechng",
        "sortType": "desc",
        "query": {
            "operator": "AND",
            "operands": [
                {"operator": "gt", "operands": ["fiftytwowkpricechng", 10]},
                {"operator": "gt", "operands": ["marketcap", 1_000_000_000]},
                {"operator": "eq", "operands": ["region", "us"]},
            ],
        },
    },
    "Income": {
        "sortField": "dividendyield",
        "sortType": "desc",
        "query": {
            "operator": "AND",
            "operands": [
                {"operator": "gt", "operands": ["dividendyield", 0.02]},
                {"operator": "gt", "operands": ["marketcap", 2_000_000_000]},
                {"operator": "eq", "operands": ["region", "us"]},
            ],
        },
    },
}


def screen_stocks(strategy: str, n: int = 10) -> list:
    """Return up to n ticker symbols matching the investment strategy."""
    template = _SCREENER_BODIES.get(strategy, _SCREENER_BODIES["Balanced"])
    body = {
        "offset": 0,
        "size": max(n * 3, 30),
        "quoteType": "equity",
        "userId": "",
        "userIdType": "guid",
        "sortField": template["sortField"],
        "sortType": template["sortType"],
        "query": template["query"],
    }
    try:
        screener = yf.Screener()
        screener.set_body(body)
        quotes = screener.response.get("quotes", [])
        tickers = [q["symbol"] for q in quotes if q.get("symbol")]
        tickers = [t for t in tickers if t and "." not in t][:n]
        if len(tickers) >= max(n // 2, 1):
            return tickers
    except Exception:
        pass

    return FALLBACK_TICKERS.get(strategy, FALLBACK_TICKERS["Balanced"])[:n]
