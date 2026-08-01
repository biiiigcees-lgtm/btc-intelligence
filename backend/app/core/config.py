"""Environment configuration for the BTCUSD intelligence engine."""
import os

SYMBOL = os.getenv("SYMBOL", "BTCUSDT")
INTERVAL = os.getenv("INTERVAL", "15m")
SEED = int(os.getenv("SEED", "1337"))

# "auto" = try Binance, fall back to simulator; "binance" = only Binance; "sim" = only simulator
FEED_MODE = os.getenv("FEED_MODE", "auto").lower()

# Store backend: "1" forces in-memory (no external DBs needed for the vertical slice)
MEMORY_STORE = os.getenv("MEMORY_STORE", "0") == "1"
TIMESCALE_DSN = os.getenv("TIMESCALE_DSN", "postgresql://btc:btc@localhost:5432/btc_intel")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

BINANCE_REST_BASE = "https://api.binance.com"
BINANCE_WS_BASE = "wss://stream.binance.com:9443/ws"

# Cohort size for the Lorentzian classifier (history of states to search).
LORENTZ_COHORT = 900
LORENTZ_NEIGHBORS = 8
