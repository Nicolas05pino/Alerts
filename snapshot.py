import io
import time
import threading
import requests
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # backend no-interactivo, seguro para hilos
import mplfinance as mpf
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from datetime import datetime, timezone

# ── Credenciales ──────────────────────────────────────────────────────────────
TELEGRAM_TOKEN   = "7888729406:AAFEAy6pkjdxRn1CTnCOBhodakvbOVfUpmw"
TELEGRAM_CHAT_ID = 2012080643

# ── Configuración ─────────────────────────────────────────────────────────────
SYMBOL       = "BCHUSDT"
TIMEFRAME    = "1h"
TIMEFRAMES   = ["1h", "4h"]   # temporalidades monitoreadas
CHECK_EVERY  = 5          # segundos entre chequeos de precio live
BAND_REFRESH = 12         # recalcula bandas/RSI cada BAND_REFRESH × CHECK_EVERY s

CHART_LIMIT  = 200        # velas en el snapshot
ALERT_COOLDOWN = 3600     # segundos mínimos entre alertas por moneda/tf

NWE_H        = 8.0        # bandwidth del kernel gaussiano
NWE_MULT     = 3.0        # multiplicador del envelope
NWE_LOOKBACK = 500        # barras para el cálculo NWE

_snapshot_lock = threading.Lock()   # evita llamadas concurrentes a matplotlib


# ── NWE – Nadaraya-Watson Envelope ───────────────────────────────────────────

def _gauss(x: np.ndarray, h: float) -> np.ndarray:
    return np.exp(-(x ** 2) / (h * h * 2))


def nwe_calc(closes: np.ndarray, h: float, mult: float, lookback: int):
    """
    NWE modo repainting (kernel centrado en cada barra).
    Retorna (nwe, upper, lower) en orden cronológico (oldest → newest).
    """
    use  = min(lookback, len(closes))
    src  = closes[-use:][::-1]               # [0] = barra más reciente
    idxs = np.arange(use, dtype=float)
    W    = _gauss(idxs[:, None] - idxs[None, :], h)
    nwe  = (W * src[None, :]).sum(axis=1) / W.sum(axis=1)
    sae  = np.abs(src - nwe).mean() * mult
    nwe  = nwe[::-1]                         # orden cronológico
    return nwe, nwe + sae, nwe - sae


# ── Funciones de datos ────────────────────────────────────────────────────────

def fetch_ohlcv(limit: int = CHART_LIMIT, timeframe: str = TIMEFRAME, symbol: str = SYMBOL) -> pd.DataFrame:
    r = requests.get(
        "https://api.binance.com/api/v3/klines",
        params={"symbol": symbol, "interval": timeframe, "limit": limit},
        timeout=10,
    )
    r.raise_for_status()
    cols = ["open_time","open","high","low","close","volume",
            "close_time","qav","trades","tbbav","tbqav","ignore"]
    df = pd.DataFrame(r.json(), columns=cols)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    df = df.set_index("open_time")
    df.index.name = "Date"
    for c in ["open","high","low","close","volume"]:
        df[c] = df[c].astype(float)
    return df


def fetch_closed_closes(timeframe: str = TIMEFRAME, symbol: str = SYMBOL) -> np.ndarray:
    """Closes de velas cerradas (excluye la vela actualmente abierta)."""
    r = requests.get(
        "https://api.binance.com/api/v3/klines",
        params={"symbol": symbol, "interval": timeframe, "limit": NWE_LOOKBACK + 2},
        timeout=10,
    )
    r.raise_for_status()
    data = r.json()
    return np.array([float(row[4]) for row in data[:-1]])


def _fetch_kline_both(timeframe: str = TIMEFRAME, symbol: str = SYMBOL):
    """Retorna (closes_cerradas, closes_todas) en una sola llamada API.
    NWE usa solo cerradas para evitar repainting; RSI incluye la vela actual."""
    r = requests.get(
        "https://api.binance.com/api/v3/klines",
        params={"symbol": symbol, "interval": timeframe, "limit": NWE_LOOKBACK + 2},
        timeout=10,
    )
    r.raise_for_status()
    data = r.json()
    all_c = np.array([float(row[4]) for row in data])
    return all_c[:-1], all_c  # (closed_only, all_including_current)


def fetch_live_price(symbol: str = SYMBOL) -> float:
    r = requests.get(
        "https://api.binance.com/api/v3/ticker/price",
        params={"symbol": symbol},
        timeout=5,
    )
    r.raise_for_status()
    return float(r.json()["price"])


# ── Indicadores ───────────────────────────────────────────────────────────────

def _rsi_last(closes: np.ndarray, period: int = 14) -> float:
    """RSI con suavizado de Wilder (RMA) — idéntico a TradingView."""
    delta    = np.diff(closes)
    gain     = np.where(delta > 0, delta, 0.0)
    loss     = np.where(delta < 0, -delta, 0.0)
    avg_gain = gain[:period].mean()
    avg_loss = loss[:period].mean()
    for g, l in zip(gain[period:], loss[period:]):
        avg_gain = (avg_gain * (period - 1) + g) / period
        avg_loss = (avg_loss * (period - 1) + l) / period
    return 100.0 if avg_loss == 0 else 100 - (100 / (1 + avg_gain / avg_loss))


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    # EMA 200
    df["ema200"] = df["close"].ewm(span=200, adjust=False).mean()

    # Bollinger Bands (20, 2σ)
    sma20        = df["close"].rolling(20).mean()
    std20        = df["close"].rolling(20).std()
    df["bb_up"]  = sma20 + 2 * std20
    df["bb_dn"]  = sma20 - 2 * std20

    # RSI (14) — suavizado de Wilder (RMA), igual que TradingView
    delta     = df["close"].diff()
    gain      = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss      = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    df["rsi"] = 100 - (100 / (1 + gain / loss))

    # Fractales Bill Williams (ventana 5 velas)
    offset    = (df["high"].max() - df["low"].min()) * 0.003
    highs     = df["high"].values
    lows      = df["low"].values
    n         = len(df)
    frac_bear = [float("nan")] * n
    frac_bull = [float("nan")] * n
    for i in range(2, n - 2):
        if (highs[i] > highs[i-2] and highs[i] > highs[i-1]
                and highs[i] > highs[i+1] and highs[i] > highs[i+2]):
            frac_bear[i] = highs[i] + offset
        if (lows[i] < lows[i-2] and lows[i] < lows[i-1]
                and lows[i] < lows[i+1] and lows[i] < lows[i+2]):
            frac_bull[i] = lows[i] - offset
    df["frac_bear"] = frac_bear
    df["frac_bull"] = frac_bull

    # NWE
    _, nwe_up, nwe_dn = nwe_calc(df["close"].values, NWE_H, NWE_MULT, NWE_LOOKBACK)
    df["nwe_up"] = nwe_up
    df["nwe_dn"] = nwe_dn

    return df


# ── Gráfica ───────────────────────────────────────────────────────────────────

def build_chart(df: pd.DataFrame, timeframe: str = TIMEFRAME, symbol: str = SYMBOL):
    price_now  = df["close"].iloc[-1]
    price_prev = df["close"].iloc[0]
    change_pct = (price_now - price_prev) / price_prev * 100
    arrow      = "▲" if change_pct >= 0 else "▼"

    mc = mpf.make_marketcolors(
        up="#26a69a", down="#ef5350",
        edge={"up": "#26a69a", "down": "#ef5350"},
        wick={"up": "#26a69a", "down": "#ef5350"},
        volume={"up": "#26a69a55", "down": "#ef535055"},
    )
    style = mpf.make_mpf_style(
        base_mpf_style="nightclouds",
        marketcolors=mc,
        facecolor="#131722", edgecolor="#2a2e39", figcolor="#131722",
        gridcolor="#1e222d", gridstyle="-", gridaxis="both",
        rc={
            "axes.labelcolor": "#787b86",
            "xtick.color":     "#787b86",
            "ytick.color":     "#787b86",
            "axes.edgecolor":  "#2a2e39",
            "font.size":       8,
        },
    )

    apds = [
        # Bollinger Bands
        mpf.make_addplot(df["bb_up"], color="#1565c0cc", panel=0),
        mpf.make_addplot(df["bb_dn"], color="#1565c0cc", panel=0),
        # EMA 200
        mpf.make_addplot(df["ema200"], color="#2962ff", panel=0),
        # NWE (solo bandas, sin línea media)
        mpf.make_addplot(df["nwe_up"], color="#00e676cc", panel=0),
        mpf.make_addplot(df["nwe_dn"], color="#ff6d00cc", panel=0),
        # Fractales
        mpf.make_addplot(df["frac_bear"], type="scatter", markersize=50,
                         marker="v", color="#ef5350", panel=0),
        mpf.make_addplot(df["frac_bull"], type="scatter", markersize=50,
                         marker="^", color="#26a69a", panel=0),
        # RSI (solo la línea de datos; las referencias se dibujan con axhline)
        mpf.make_addplot(df["rsi"], color="#7e57c2", panel=2, ylabel="RSI (14)"),
    ]

    fig, axes = mpf.plot(
        df,
        type="candle",
        style=style,
        addplot=apds,
        volume=True,
        volume_panel=1,
        panel_ratios=(5, 1.2, 1.5),
        figsize=(18, 11),
        tight_layout=True,
        returnfig=True,
        datetime_format="%m/%d %H:%M",
        xrotation=25,
        warn_too_much_data=9999,
    )

    # Grosores: BB up, BB dn, EMA200, NWE up, NWE dn
    lw_map   = {0: 0.8, 1: 0.8, 2: 1.2, 3: 0.8, 4: 0.8}
    non_grid = [l for l in axes[0].get_lines() if l.get_color() not in ("#1e222d", "none", "")]
    for i, line in enumerate(non_grid):
        line.set_linewidth(lw_map.get(i, 1.0))

    axes[0].set_title(
        f"  {symbol} · {timeframe.upper()}    ${price_now:,.2f}   {arrow} {change_pct:+.2f}%"
        f"   ({CHART_LIMIT} velas)",
        color="#d1d4dc", fontsize=12, fontweight="bold", loc="left", pad=10,
    )

    legend_items = [
        Line2D([0],[0], color="#2962ff", lw=1.5, label="EMA 200"),
        Line2D([0],[0], color="#1565c0", lw=1.5, label="BB (20, 2σ)"),
        Line2D([0],[0], color="#00e676", lw=1.0, linestyle="--", label="NWE Upper"),
        Line2D([0],[0], color="#ff6d00", lw=1.0, linestyle="--", label="NWE Lower"),
        Line2D([0],[0], color="#ef5350", marker="v", lw=0, markersize=7, label="Fractal bajista"),
        Line2D([0],[0], color="#26a69a", marker="^", lw=0, markersize=7, label="Fractal alcista"),
    ]
    axes[0].legend(
        handles=legend_items, loc="upper left",
        facecolor="#1e222d", edgecolor="#2a2e39",
        labelcolor="#d1d4dc", fontsize=8, framealpha=0.9,
    )

    axes[0].axhline(price_now, color="#d1d4dc", linewidth=0.6, linestyle="--", alpha=0.5)
    axes[0].annotate(
        f"${price_now:,.2f}",
        xy=(1, price_now), xycoords=("axes fraction", "data"),
        xytext=(4, 0), textcoords="offset points",
        color="#131722", fontsize=7.5, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3",
                  facecolor="#26a69a" if change_pct >= 0 else "#ef5350",
                  edgecolor="none"),
    )

    # ── Panel RSI ─────────────────────────────────────────────────────────────
    rsi_now   = df["rsi"].iloc[-1]
    rsi_color = "#ef5350" if rsi_now > 80 else "#26a69a" if rsi_now < 20 else "#7e57c2"

    # RSI es el panel más bajo — encontrarlo por posición Y es más robusto
    # que subplotspec (cuya comparación == falla en ciertas versiones de matplotlib)
    rsi_ax = next(
        (ax for ax in fig.axes if "RSI" in (ax.get_ylabel() or "")),
        min(fig.axes, key=lambda ax: ax.get_position().y0),
    )
    rsi_pos = rsi_ax.get_position()
    for ax in fig.axes:
        pos = ax.get_position()
        if (abs(pos.y0 - rsi_pos.y0) < 0.01
                and abs(pos.height - rsi_pos.height) < 0.01):
            ax.set_ylim(0, 100)

    rsi_ax.axhline(80,      color="#ef5350", linestyle="--", linewidth=0.8, alpha=0.85)
    rsi_ax.axhline(20,      color="#26a69a", linestyle="--", linewidth=0.8, alpha=0.85)
    rsi_ax.axhline(50,      color="#787b86", linestyle=":",  linewidth=0.8, alpha=0.70)
    rsi_ax.axhline(rsi_now, color=rsi_color, linestyle="--", linewidth=0.5, alpha=0.70)

    rsi_ax.text(
        0.005, 0.97, f"RSI(14)  {rsi_now:.2f}",
        transform=rsi_ax.transAxes, color=rsi_color,
        fontsize=8, fontweight="bold", va="top",
    )
    rsi_ax.annotate(
        f"{rsi_now:.1f}",
        xy=(1, rsi_now), xycoords=("axes fraction", "data"),
        xytext=(4, 0), textcoords="offset points",
        color="#131722", fontsize=7.5, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=rsi_color, edgecolor="none"),
    )

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="#131722")
    plt.close(fig)
    buf.seek(0)
    return buf, price_now, change_pct


# ── Telegram ──────────────────────────────────────────────────────────────────

def send_text(msg: str) -> None:
    try:
        requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            json={"chat_id": TELEGRAM_CHAT_ID, "text": msg, "parse_mode": "HTML"},
            timeout=10,
        )
    except Exception as e:
        print(f"[Telegram error] {e}")


def send_photo(buf: io.BytesIO, caption: str) -> None:
    buf.seek(0)
    try:
        requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto",
            files={"photo": ("chart.png", buf, "image/png")},
            data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption, "parse_mode": "Markdown"},
            timeout=20,
        )
    except Exception as e:
        print(f"[Telegram error] {e}")


def poll_commands(last_update_id: list, mode: str = "single") -> None:
    """Hilo daemon que escucha comandos. En modo top30 /foto no está disponible."""
    COMMANDS = {"/foto", "/f", "/snapshot"}
    while True:
        try:
            r = requests.get(
                f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/getUpdates",
                params={"offset": last_update_id[0] + 1, "timeout": 30},
                timeout=35,
            )
            r.raise_for_status()
            for upd in r.json().get("result", []):
                last_update_id[0] = upd["update_id"]
                text = upd.get("message", {}).get("text", "").strip().lower()
                if text.split("@")[0] in COMMANDS:
                    if mode == "top30":
                        send_text("ℹ️ Modo <b>Top 30</b> activo — /foto no disponible en este modo.")
                        continue
                    print(f"[Telegram] Comando '{text}' recibido — generando snapshots...")
                    for tf in TIMEFRAMES:
                        buf, price, change_pct, rsi, nwe_up, nwe_dn = fresh_snapshot(tf)
                        arrow = "▲" if change_pct >= 0 else "▼"
                        send_photo(buf,
                            f"📸 *Snapshot {tf.upper()} — {SYMBOL}*\n"
                            f"💰 `${price:,.2f}` {arrow} `{change_pct:+.2f}%`\n"
                            f"📊 RSI(14): `{rsi:.2f}`\n"
                            f"📐 NWE: `{nwe_dn:,.0f}` – `{nwe_up:,.0f}`\n"
                            f"⏰ `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}`"
                        )
        except Exception as e:
            print(f"[Poll error] {e}")
            time.sleep(5)


def fresh_snapshot(timeframe: str = TIMEFRAME, symbol: str = SYMBOL):
    """Descarga datos frescos, calcula indicadores y genera el chart."""
    with _snapshot_lock:
        df = fetch_ohlcv(timeframe=timeframe, symbol=symbol)
        df = add_indicators(df)
        buf, price, change_pct = build_chart(df, timeframe=timeframe, symbol=symbol)
        rsi    = float(df["rsi"].iloc[-1])
        nwe_up = float(df["nwe_up"].iloc[-1])
        nwe_dn = float(df["nwe_dn"].iloc[-1])
        return buf, price, change_pct, rsi, nwe_up, nwe_dn


# ── Selección de modo ─────────────────────────────────────────────────────────

def ask_monitoring_mode() -> tuple:
    """
    Envía botones inline a Telegram y espera que el usuario elija el modo.
    Retorna ('single' | 'top30', last_update_id).
    """
    keyboard = {"inline_keyboard": [[
        {"text": "📌 Una moneda", "callback_data": "single"},
        {"text": "🏆 Top 30 CoinMarketCap (4h)", "callback_data": "top30"},
        {"text": "🔀 Ambas", "callback_data": "both"},
    ]]}
    requests.post(
        f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
        json={
            "chat_id": TELEGRAM_CHAT_ID,
            "text": (
                "🤖 *Bot iniciado — elige el modo de monitoreo:*\n\n"
                f"📌 *Una moneda* — alertas 1h y 4h para `{SYMBOL}`\n"
                "🏆 *Top 30 CoinMarketCap* — alertas 4h para las 30 mayores capitalizaciones\n"
                f"🔀 *Ambas* — una moneda (1h+4h) + Top 30 (4h) simultáneamente"
            ),
            "parse_mode": "Markdown",
            "reply_markup": keyboard,
        },
        timeout=10,
    )
    last_id = -1
    while True:
        try:
            r = requests.get(
                f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/getUpdates",
                params={"offset": last_id + 1, "timeout": 30},
                timeout=35,
            )
            r.raise_for_status()
            for upd in r.json().get("result", []):
                last_id = upd["update_id"]
                cb = upd.get("callback_query")
                if cb and cb.get("data") in ("single", "top30", "both"):
                    requests.post(
                        f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/answerCallbackQuery",
                        json={"callback_query_id": cb["id"]},
                        timeout=5,
                    )
                    choice = cb["data"]
                    label = ("📌 Una moneda" if choice == "single"
                             else "🏆 Top 30 CoinMarketCap" if choice == "top30"
                             else "🔀 Ambas")
                    send_text(f"✅ Modo seleccionado: <b>{label}</b>. Iniciando...")
                    return choice, last_id
        except Exception as e:
            print(f"[ask_mode error] {e}")
            time.sleep(3)


def fetch_top30_symbols() -> list:
    """
    Top 30 por capitalización en CoinGecko, filtrados a los que tienen
    par XUSDT activo en Binance.
    """
    send_text("⏳ Consultando top 30 en CoinGecko...")
    try:
        r = requests.get(
            "https://api.coingecko.com/api/v3/coins/markets",
            params={"vs_currency": "usd", "order": "market_cap_desc",
                    "per_page": 60, "page": 1, "sparkline": "false"},
            timeout=15,
        )
        r.raise_for_status()
        coins = r.json()
    except Exception as e:
        send_text(f"❌ Error CoinGecko: {e}. Usando {SYMBOL}.")
        return [SYMBOL]

    try:
        ex = requests.get("https://api.binance.com/api/v3/exchangeInfo", timeout=15)
        binance_syms = {s["symbol"] for s in ex.json()["symbols"] if s["status"] == "TRADING"}
    except Exception:
        binance_syms = set()

    stablecoins = {"USDT", "USDC", "DAI", "BUSD", "TUSD", "FDUSD", "USDP", "USDD", "PYUSD"}
    result = []
    for coin in coins:
        base = coin["symbol"].upper()
        if base in stablecoins:
            continue
        sym = base + "USDT"
        if not binance_syms or sym in binance_syms:
            result.append(sym)
            if len(result) >= 30:
                break

    send_text(f"✅ {len(result)} monedas listas:\n" + ", ".join(result))
    return result


# ── Loops de monitoreo ────────────────────────────────────────────────────────

def _run_single(last_id: int) -> None:
    """Monitoreo de una sola moneda en 1h y 4h."""
    last_update_id = [last_id]
    threading.Thread(target=poll_commands, args=(last_update_id, "single"), daemon=True).start()
    print("✅ Polling activo (/foto, /f, /snapshot)")

    tf_state = {}
    for tf in TIMEFRAMES:
        closes_closed, closes_all = _fetch_kline_both(tf)
        _, u, l = nwe_calc(closes_closed, NWE_H, NWE_MULT, NWE_LOOKBACK)
        nwe_u = float(u[-1])
        nwe_l = float(l[-1])
        tf_state[tf] = {
            "nwe_upper":        nwe_u,
            "nwe_lower":        nwe_l,
            "rsi":              _rsi_last(closes_all),
            "prev_rsi_zone":    "normal",
            "prev_above_upper": False,
            "prev_below_lower": False,
            "last_alert_at":    0.0,
        }

    iteration = 0

    while True:
        try:
            if iteration % BAND_REFRESH == 0:
                for tf in TIMEFRAMES:
                    closes_closed, closes_all = _fetch_kline_both(tf)
                    _, u, l = nwe_calc(closes_closed, NWE_H, NWE_MULT, NWE_LOOKBACK)
                    tf_state[tf]["nwe_upper"] = float(u[-1])
                    tf_state[tf]["nwe_lower"] = float(l[-1])
                    rsi = _rsi_last(closes_all)
                    tf_state[tf]["rsi"] = rsi
                    ts = datetime.now().strftime("%H:%M:%S")
                    print(f"[{ts}] [{tf}] U={tf_state[tf]['nwe_upper']:,.0f}"
                          f"  L={tf_state[tf]['nwe_lower']:,.0f}  RSI={rsi:.1f}")

                    prev_zone = tf_state[tf]["prev_rsi_zone"]
                    if rsi > 80 and prev_zone != "ob":
                        tf_state[tf]["prev_rsi_zone"] = "ob"
                        now_t = time.time()
                        if now_t - tf_state[tf]["last_alert_at"] >= ALERT_COOLDOWN:
                            tf_state[tf]["last_alert_at"] = now_t
                            try:
                                buf, p, _, _, nu, nl = fresh_snapshot(tf)
                                send_photo(buf,
                                    f"🔴 *RSI SOBRECOMPRADO {tf.upper()} — {SYMBOL}*\n"
                                    f"📊 RSI: `{rsi:.1f}` (> 80)\n"
                                    f"💰 Precio: `${p:,.2f}`\n"
                                    f"📐 NWE: `{nl:,.0f}` – `{nu:,.0f}`\n"
                                    f"⏰ `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}`"
                                )
                            except Exception as e:
                                print(f"[Alert RSI ob {tf}] {e}")
                    elif rsi < 20 and prev_zone != "os":
                        tf_state[tf]["prev_rsi_zone"] = "os"
                        now_t = time.time()
                        if now_t - tf_state[tf]["last_alert_at"] >= ALERT_COOLDOWN:
                            tf_state[tf]["last_alert_at"] = now_t
                            try:
                                buf, p, _, _, nu, nl = fresh_snapshot(tf)
                                send_photo(buf,
                                    f"🟢 *RSI SOBREVENDIDO {tf.upper()} — {SYMBOL}*\n"
                                    f"📊 RSI: `{rsi:.1f}` (< 20)\n"
                                    f"💰 Precio: `${p:,.2f}`\n"
                                    f"📐 NWE: `{nl:,.0f}` – `{nu:,.0f}`\n"
                                    f"⏰ `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}`"
                                )
                            except Exception as e:
                                print(f"[Alert RSI os {tf}] {e}")
                    elif 20 <= rsi <= 80:
                        tf_state[tf]["prev_rsi_zone"] = "normal"

            live = fetch_live_price()
            ts   = datetime.now().strftime("%H:%M:%S")
            bands_str = "   ".join(
                f"[{tf}] U={st['nwe_upper']:,.0f} L={st['nwe_lower']:,.0f}"
                for tf, st in tf_state.items()
            )
            print(f"[{ts}]  ${live:,.2f}   {bands_str}")

            for tf, st in tf_state.items():
                nwe_u       = st["nwe_upper"]
                nwe_l       = st["nwe_lower"]
                rsi_c       = st["rsi"]
                above_upper = live > nwe_u
                below_lower = live < nwe_l
                alert_upper = above_upper and not st["prev_above_upper"]
                alert_lower = below_lower and not st["prev_below_lower"]
                tf_state[tf]["prev_above_upper"] = above_upper
                tf_state[tf]["prev_below_lower"] = below_lower
                now_t = time.time()
                if (alert_upper or alert_lower) and now_t - st["last_alert_at"] >= ALERT_COOLDOWN:
                    tf_state[tf]["last_alert_at"] = now_t
                    if alert_upper:
                        try:
                            buf, _, _, _, _, _ = fresh_snapshot(tf)
                            send_photo(buf,
                                f"🔴 *RUPTURA NWE SUPERIOR ▼ {tf.upper()} — {SYMBOL}*\n"
                                f"💰 Precio: `${live:,.2f}` cruzó `${nwe_u:,.2f}`\n"
                                f"📊 RSI({tf}): `{rsi_c:.1f}` | Señal bajista potencial\n"
                                f"⏰ `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}`"
                            )
                        except Exception as e:
                            print(f"[Alert NWE upper {tf}] {e}")
                    else:
                        try:
                            buf, _, _, _, _, _ = fresh_snapshot(tf)
                            send_photo(buf,
                                f"🟢 *RUPTURA NWE INFERIOR ▲ {tf.upper()} — {SYMBOL}*\n"
                                f"💰 Precio: `${live:,.2f}` rompió `${nwe_l:,.2f}`\n"
                                f"📊 RSI({tf}): `{rsi_c:.1f}` | Señal alcista potencial\n"
                                f"⏰ `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}`"
                            )
                        except Exception as e:
                            print(f"[Alert NWE lower {tf}] {e}")

        except requests.exceptions.RequestException as e:
            print(f"[Network] {e}")
        except Exception as e:
            print(f"[Error] {e}")

        iteration += 1
        time.sleep(CHECK_EVERY)


def _run_top30(symbols: list, last_id: int, start_polling: bool = True) -> None:
    """Monitoreo de las 30 mayores monedas en temporalidad 4h."""
    TF = "4h"

    # Precios iniciales en una sola llamada
    try:
        r_p = requests.get("https://api.binance.com/api/v3/ticker/price", timeout=10)
        price_map_init = {item["symbol"]: float(item["price"]) for item in r_p.json()}
    except Exception:
        price_map_init = {}

    state = {}
    for sym in symbols:
        try:
            closes_closed, closes_all = _fetch_kline_both(timeframe=TF, symbol=sym)
            _, u, l = nwe_calc(closes_closed, NWE_H, NWE_MULT, NWE_LOOKBACK)
            nwe_u = float(u[-1])
            nwe_l = float(l[-1])
            state[sym] = {
                "nwe_upper":        nwe_u,
                "nwe_lower":        nwe_l,
                "rsi":              _rsi_last(closes_all),
                "prev_rsi_zone":    "normal",
                "prev_price":       price_map_init.get(sym, 0.0),
                "prev_above_upper": False,
                "prev_below_lower": False,
                "last_alert_at":    0.0,
            }
            print(f"[Init] {sym}  U={nwe_u:,.2f}  L={nwe_l:,.2f}  RSI={state[sym]['rsi']:.1f}")
        except Exception as e:
            print(f"[Init] {sym} — omitido: {e}")

    if start_polling:
        last_update_id = [last_id]
        threading.Thread(target=poll_commands, args=(last_update_id, "top30"), daemon=True).start()
    print(f"✅ Top30 iniciado — {len(state)} monedas en {TF}")

    iteration = 0
    while True:
        try:
            if iteration % BAND_REFRESH == 0:
                for sym in list(state.keys()):
                    try:
                        closes_closed, closes_all = _fetch_kline_both(timeframe=TF, symbol=sym)
                        _, u, l = nwe_calc(closes_closed, NWE_H, NWE_MULT, NWE_LOOKBACK)
                        state[sym]["nwe_upper"] = float(u[-1])
                        state[sym]["nwe_lower"] = float(l[-1])
                        rsi = _rsi_last(closes_all)
                        state[sym]["rsi"] = rsi
                        ts = datetime.now().strftime("%H:%M:%S")
                        print(f"[{ts}] {sym} [{TF}]  U={state[sym]['nwe_upper']:,.2f}"
                              f"  L={state[sym]['nwe_lower']:,.2f}  RSI={rsi:.1f}")

                        prev_zone = state[sym]["prev_rsi_zone"]
                        if rsi > 80 and prev_zone != "ob":
                            state[sym]["prev_rsi_zone"] = "ob"
                            now_t = time.time()
                            if now_t - state[sym]["last_alert_at"] >= ALERT_COOLDOWN:
                                state[sym]["last_alert_at"] = now_t
                                try:
                                    buf, p, _, _, nu, nl = fresh_snapshot(TF, sym)
                                    send_photo(buf,
                                        f"🔴 *RSI SOBRECOMPRADO 4H — {sym}*\n"
                                        f"📊 RSI: `{rsi:.1f}` (> 80)\n"
                                        f"💰 Precio: `${p:,.2f}`\n"
                                        f"📐 NWE: `{nl:,.0f}` – `{nu:,.0f}`\n"
                                        f"⏰ `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}`"
                                    )
                                except Exception as e:
                                    print(f"[Alert RSI ob {sym}] {e}")
                        elif rsi < 20 and prev_zone != "os":
                            state[sym]["prev_rsi_zone"] = "os"
                            now_t = time.time()
                            if now_t - state[sym]["last_alert_at"] >= ALERT_COOLDOWN:
                                state[sym]["last_alert_at"] = now_t
                                try:
                                    buf, p, _, _, nu, nl = fresh_snapshot(TF, sym)
                                    send_photo(buf,
                                        f"🟢 *RSI SOBREVENDIDO 4H — {sym}*\n"
                                        f"📊 RSI: `{rsi:.1f}` (< 20)\n"
                                        f"💰 Precio: `${p:,.2f}`\n"
                                        f"📐 NWE: `{nl:,.0f}` – `{nu:,.0f}`\n"
                                        f"⏰ `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}`"
                                    )
                                except Exception as e:
                                    print(f"[Alert RSI os {sym}] {e}")
                        elif 20 <= rsi <= 80:
                            state[sym]["prev_rsi_zone"] = "normal"
                    except Exception as e:
                        print(f"[Band refresh] {sym}: {e}")

            # Todos los precios en una sola llamada
            r_prices = requests.get("https://api.binance.com/api/v3/ticker/price", timeout=10)
            r_prices.raise_for_status()
            price_map = {item["symbol"]: float(item["price"]) for item in r_prices.json()}
            ts = datetime.now().strftime("%H:%M:%S")
            print(f"[{ts}] Top30 tick — {len(state)} monedas")

            for sym, st in state.items():
                live = price_map.get(sym)
                if live is None:
                    continue
                nwe_u       = st["nwe_upper"]
                nwe_l       = st["nwe_lower"]
                rsi_c       = st["rsi"]
                above_upper = live > nwe_u
                below_lower = live < nwe_l
                alert_upper = above_upper and not st["prev_above_upper"]
                alert_lower = below_lower and not st["prev_below_lower"]
                state[sym]["prev_price"]       = live
                state[sym]["prev_above_upper"] = above_upper
                state[sym]["prev_below_lower"] = below_lower
                now_t = time.time()
                if (alert_upper or alert_lower) and now_t - st["last_alert_at"] >= ALERT_COOLDOWN:
                    state[sym]["last_alert_at"] = now_t
                    if alert_upper:
                        try:
                            buf, _, _, _, _, _ = fresh_snapshot(TF, sym)
                            send_photo(buf,
                                f"🔴 *RUPTURA NWE SUPERIOR ▼ 4H — {sym}*\n"
                                f"💰 Precio: `${live:,.2f}` cruzó `${nwe_u:,.2f}`\n"
                                f"📊 RSI(4h): `{rsi_c:.1f}` | Señal bajista potencial\n"
                                f"⏰ `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}`"
                            )
                        except Exception as e:
                            print(f"[Alert NWE upper {sym}] {e}")
                    else:
                        try:
                            buf, _, _, _, _, _ = fresh_snapshot(TF, sym)
                            send_photo(buf,
                                f"🟢 *RUPTURA NWE INFERIOR ▲ 4H — {sym}*\n"
                                f"💰 Precio: `${live:,.2f}` rompió `${nwe_l:,.2f}`\n"
                                f"📊 RSI(4h): `{rsi_c:.1f}` | Señal alcista potencial\n"
                                f"⏰ `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}`"
                            )
                        except Exception as e:
                            print(f"[Alert NWE lower {sym}] {e}")

        except requests.exceptions.RequestException as e:
            print(f"[Network] {e}")
        except Exception as e:
            print(f"[Error] {e}")

        iteration += 1
        time.sleep(CHECK_EVERY)


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    print(f"[{now}] Bot iniciado — esperando selección de modo en Telegram...")

    mode, last_id = ask_monitoring_mode()
    print(f"[Modo seleccionado] {mode}")

    if mode == "single":
        _run_single(last_id)
    elif mode == "top30":
        symbols = fetch_top30_symbols()
        _run_top30(symbols, last_id)
    else:  # both
        symbols = fetch_top30_symbols()
        threading.Thread(target=_run_single, args=(last_id,), daemon=True).start()
        _run_top30(symbols, last_id, start_polling=False)


if __name__ == "__main__":
    main()
