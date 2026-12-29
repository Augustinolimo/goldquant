"""Alpaca PAPER connector. It follows one rule (trend_voltarget) with GLD shares.

Safety: the address is fixed to the paper server (no setting can change it), long only,
GLD only, size capped, preview unless --confirm, one order per side per data date.
Keys come from the environment (ALPACA_PAPER_KEY / ALPACA_PAPER_SECRET) and are never logged.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

from .strategies import signals

PAPER_URL = "https://paper-api.alpaca.markets"
SYMBOL = "GLD"
RULE = "trend_voltarget"
ALLOCATION = 0.10       # share of paper equity used when the rule says 100%
MIN_TRADE = 0.02        # ignore changes smaller than this share of equity
MAX_DATA_AGE = 4        # calendar days


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None     # never forward keys to another address


def http(method: str, path: str, body: dict | None = None):
    """Return parsed JSON, or None for 404."""
    key, secret = os.getenv("ALPACA_PAPER_KEY"), os.getenv("ALPACA_PAPER_SECRET")
    if not key or not secret:
        raise SystemExit("Keys not found. Save ALPACA_PAPER_KEY and ALPACA_PAPER_SECRET as "
                         "Codespaces secrets, then stop and reopen the codespace.")
    req = urllib.request.Request(
        PAPER_URL + path, method=method,
        data=json.dumps(body).encode() if body else None,
        headers={"APCA-API-KEY-ID": key.strip(), "APCA-API-SECRET-KEY": secret.strip(),
                 "Content-Type": "application/json"})
    try:
        with urllib.request.build_opener(_NoRedirect).open(req, timeout=30) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        if e.code in (401, 403) and method == "GET":
            raise SystemExit("Alpaca rejected the keys. Check they are PAPER keys.")
        raise SystemExit(f"Alpaca error {e.code}: {e.read().decode()[:300]}")


def status(api: Callable = http) -> str:
    a = api("GET", "/v2/account")
    p = api("GET", f"/v2/positions/{SYMBOL}")
    held = f"{p['qty']} {SYMBOL} (${float(p['market_value']):,.2f})" if p else f"no {SYMBOL}"
    return (f"PAPER account  status {a['status']}\n"
            f"Equity ${float(a['equity']):,.2f}  cash ${float(a['cash']):,.2f}\nHolding {held}")


def trade(d: pd.DataFrame, confirm: bool, today: date, out: Path,
          api: Callable = http) -> str:
    day, price = d.index[-1].date(), float(d.close.iloc[-1])
    age = (today - day).days
    if not 0 <= age <= MAX_DATA_AGE:
        return f"STALE DATA ({day}). Run: python -m scripts.fetch_long"
    weight = float(signals(d)[RULE].loc[d.index[-1]])
    account = api("GET", "/v2/account")
    if account["status"] != "ACTIVE" or account.get("trading_blocked"):
        return f"Account is not able to trade (status {account['status']})"
    if api("GET", f"/v2/orders?status=open&symbols={SYMBOL}"):
        return "An order is already waiting. Nothing sent."
    equity = float(account["equity"])
    position = api("GET", f"/v2/positions/{SYMBOL}")
    held = int(float(position["qty"])) if position else 0
    if held < 0:
        return "Short GLD position found. Close it by hand; this tool is long only."
    target = int(weight * ALLOCATION * equity // price)
    change = target - held
    head = (f"Data {day}  rule says {weight:.0%}\n"
            f"Hold {held} {SYMBOL}, target {target} (about ${target * price:,.0f})")
    if change == 0 or (target > 0 and abs(change) * price < MIN_TRADE * equity):
        return head + "\nNo order needed."
    side = "buy" if change > 0 else "sell"
    order = {"symbol": SYMBOL, "qty": str(abs(change)), "side": side, "type": "market",
             "time_in_force": "day", "client_order_id": f"goldquant-{day}-{side}"}
    what = f"{side.upper()} {abs(change)} {SYMBOL}"
    if not confirm:
        return f"{head}\nPREVIEW: {what}. Nothing sent. Add --confirm to send."
    reply = api("POST", "/v2/orders", order)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "broker_log.jsonl").open("a") as fh:
        fh.write(json.dumps({"time": datetime.now(timezone.utc).isoformat(), "data": str(day),
                             "order": order, "status": reply.get("status")}) + "\n")
    return (f"{head}\nSENT to PAPER: {what} ({reply.get('status')}).\n"
            "Outside US market hours it waits for the next open.")
