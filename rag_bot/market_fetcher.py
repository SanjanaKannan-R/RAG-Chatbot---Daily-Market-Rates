"""Fetch and format Daily India Market Reports from endpoints declared in the n8n workflow JSON."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
from typing import Any

import requests

from rag_bot.chunker import DocumentChunk

_QUERY_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)*")
_CURRENCY_CODES = ("EUR", "GBP", "AED", "SAR", "SGD", "AUD", "CAD", "JPY", "CHF", "QAR", "KWD", "MYR")


def format_indian_number(value: float | int, decimals: int = 2) -> str:
    """Format a number using Indian digit grouping (e.g., 1,25,000 or 81,250.50)."""
    num = float(value)
    sign = "-" if num < 0 else ""
    abs_num = abs(num)

    if abs_num.is_integer():
        int_part = str(int(abs_num))
        frac_part = ""
    else:
        formatted = f"{abs_num:.{decimals}f}".rstrip("0").rstrip(".")
        if "." in formatted:
            int_part, frac_part = formatted.split(".", 1)
            frac_part = f".{frac_part}"
        else:
            int_part = formatted
            frac_part = ""

    if len(int_part) <= 3:
        grouped = int_part
    else:
        last_three = int_part[-3:]
        rest = int_part[:-3]
        groups: list[str] = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        grouped = ",".join(reversed(groups)) + "," + last_three
    return f"{sign}{grouped}{frac_part}"


def extract_endpoints_from_workflow(workflow_path: str | Path) -> tuple[str | None, str | None]:
    """Read HTTP Request node URLs from an n8n workflow JSON, respecting env overrides."""
    bullion_url = os.getenv("BULLION_API_URL")
    exchange_url = os.getenv("EXCHANGE_RATE_API_URL")

    path = Path(workflow_path)
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        for node in data.get("nodes", []):
            if not isinstance(node, dict):
                continue
            url = (node.get("parameters") or {}).get("url")
            if not isinstance(url, str):
                continue
            lowered = url.lower()
            if not bullion_url and "bullion" in lowered:
                bullion_url = url
            elif not exchange_url and ("exchangerate" in lowered or "latest/usd" in lowered):
                exchange_url = url

    return bullion_url, exchange_url


def _get_json(url: str, timeout: float) -> dict[str, Any]:
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def fetch_bullion_data(bullion_url: str, timeout: float = 25.0) -> dict[str, Any]:
    """Fetch live bullion JSON payload."""
    return _get_json(bullion_url, timeout=timeout)


def fetch_exchange_data(exchange_url: str, timeout: float = 25.0) -> dict[str, Any]:
    """Fetch live USD exchange-rate JSON payload."""
    return _get_json(exchange_url, timeout=timeout)


def fetch_live_market_data(
    bullion_url: str,
    exchange_url: str,
    timeout: float = 25.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fetch JSON payloads concurrently from the bullion and USD exchange rate endpoints."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        bullion_fut = pool.submit(fetch_bullion_data, bullion_url, timeout)
        exchange_fut = pool.submit(fetch_exchange_data, exchange_url, timeout)
        return bullion_fut.result(), exchange_fut.result()


def _find_rate(rates: list[dict[str, Any]], metal: str, purity: str) -> dict[str, Any] | None:
    for item in rates:
        if (
            str(item.get("metal", "")).lower() == metal
            and str(item.get("purity", "")) == purity
        ):
            return item
    return None


def _movement_text(change: Any) -> str:
    value = float(change)
    if value < 0:
        return f"Down by Rs. {format_indian_number(abs(value))}"
    if value > 0:
        return f"Up by Rs. {format_indian_number(value)}"
    return "No change"


def _format_rate_block(title: str, rate: dict[str, Any], unit: str) -> str:
    """Format a single metal rate using Markdown hard line breaks so lines never collapse."""
    return (
        f"{title}  \n"
        f"Price: Rs. {format_indian_number(rate['rupees'])} {unit}  \n"
        f"Change: {_movement_text(rate['change'])}"
    )


def format_direct_rate_response(
    query: str,
    bullion_payload: dict[str, Any] | None = None,
    exchange_payload: dict[str, Any] | None = None,
) -> str:
    """Format live API prices cleanly in the user's exact Daily India Market Report style."""
    lowered = query.lower()
    tokens = set(_QUERY_TOKEN_RE.findall(lowered))
    ask_gold_word = "gold" in tokens
    ask_silver = "silver" in tokens
    ask_platinum = "platinum" in tokens
    ask_all_metals = bool(tokens & {"bullion", "metal", "metals"})

    ask_24k = (
        "24k" in tokens
        or "24 karat" in lowered
        or ("999" in tokens and (ask_gold_word or not (ask_silver or ask_platinum)))
    )
    ask_22k = "22k" in tokens or "916" in tokens or "22 karat" in lowered
    ask_18k = "18k" in tokens or "750" in tokens or "18 karat" in lowered
    ask_14k = "14k" in tokens or "585" in tokens or "14 karat" in lowered
    ask_239k = "23.9k" in tokens or "995" in tokens or "23.9 karat" in lowered
    ask_any_karat = ask_24k or ask_22k or ask_18k or ask_14k or ask_239k

    ask_gold = ask_gold_word or ask_any_karat or ask_all_metals
    ask_silver = ask_silver or ask_all_metals
    ask_platinum = ask_platinum or ask_all_metals
    fx_words = {
        "usd",
        "inr",
        "dollar",
        "dollars",
        "rupee",
        "rupees",
        "currency",
        "currencies",
        "exchange",
        "fx",
        "forex",
        *(code.lower() for code in _CURRENCY_CODES),
    }
    ask_currency = bool(tokens & fx_words)

    if not (ask_gold or ask_silver or ask_platinum or ask_currency):
        ask_gold = True
        ask_silver = True
        ask_platinum = True
        ask_currency = True

    sections: list[str] = []
    meta_parts: list[str] = []

    if bullion_payload is not None and (ask_gold or ask_silver or ask_platinum):
        data_obj = bullion_payload.get("data") or {}
        rates = data_obj.get("rates")
        if not isinstance(rates, list) or not rates:
            raise ValueError("Bullion rates are missing from the API response.")

        report_date = str(data_obj.get("date") or "N/A")
        first_rate = rates[0]
        session = str(first_rate.get("session") or "N/A")
        previous_date = str(first_rate.get("previousDate") or "N/A")
        meta_parts.append(f"Report Date: {report_date} ({session} Session, vs {previous_date})")
        meta_parts.append("IBJA benchmark (excludes 3% GST & making charges)")

        if ask_gold:
            gold24 = _find_rate(rates, "gold", "999")
            gold239 = _find_rate(rates, "gold", "995")
            gold22 = _find_rate(rates, "gold", "916")
            gold18 = _find_rate(rates, "gold", "750")
            gold14 = _find_rate(rates, "gold", "585")

            gold_blocks: list[str] = []
            if (not ask_any_karat or ask_24k) and gold24:
                gold_blocks.append(_format_rate_block("24 Karat Gold (999 purity)", gold24, "per 10 grams"))
            if ask_239k and gold239:
                gold_blocks.append(_format_rate_block("23.9 Karat Gold (995 purity)", gold239, "per 10 grams"))
            if (not ask_any_karat or ask_22k) and gold22:
                gold_blocks.append(_format_rate_block("22 Karat Gold (916 purity)", gold22, "per 10 grams"))
            if (not ask_any_karat or ask_18k) and gold18:
                gold_blocks.append(_format_rate_block("18 Karat Gold (750 purity)", gold18, "per 10 grams"))
            if ask_14k and gold14:
                gold_blocks.append(_format_rate_block("14 Karat Gold (585 purity)", gold14, "per 10 grams"))

            if not gold_blocks:
                raise ValueError("Requested gold rates are missing from the API response.")
            sections.extend(gold_blocks)

        if ask_silver:
            silver = _find_rate(rates, "silver", "999")
            if not silver:
                raise ValueError("999 purity silver rate is missing from the API response.")
            sections.append(_format_rate_block("999 Purity Silver", silver, "per kilogram"))

        if ask_platinum:
            platinum = _find_rate(rates, "platinum", "999")
            if not platinum:
                raise ValueError("999 purity platinum rate is missing from the API response.")
            sections.append(_format_rate_block("999 Purity Platinum", platinum, "per 10 grams"))

    if exchange_payload is not None and ask_currency:
        conversion_rates = exchange_payload.get("conversion_rates") or {}
        inr_raw = conversion_rates.get("INR")
        if inr_raw is None:
            raise ValueError("INR exchange rate is missing from the ExchangeRate-API response.")
        inr = float(inr_raw)
        fx_lines = [f"1 US Dollar (USD) = Rs. {inr:.4f} Indian Rupees (INR)"]
        for code in _CURRENCY_CODES:
            if code.lower() in tokens and conversion_rates.get(code):
                per_usd = float(conversion_rates[code])
                if per_usd > 0:
                    fx_lines.append(f"1 {code} = Rs. {(inr / per_usd):.4f} INR")
        sections.append("  \n".join(fx_lines))
        if exchange_payload.get("time_last_update_utc"):
            meta_parts.append(f"FX Updated: {exchange_payload['time_last_update_utc']}")

    if not sections:
        raise ValueError("No live market data was available for the query.")

    footer = f"*{' | '.join(meta_parts)}*" if meta_parts else ""
    return "\n\n".join([*sections, footer]).strip()


def build_market_report_chunks(
    bullion_payload: dict[str, Any],
    exchange_payload: dict[str, Any],
) -> tuple[str, list[DocumentChunk]]:
    """Format the Daily India Market Report and produce focused RAG DocumentChunks."""
    data_obj = bullion_payload.get("data") or {}
    rates = data_obj.get("rates")
    conversion_rates = exchange_payload.get("conversion_rates") or {}
    inr_raw = conversion_rates.get("INR")

    if not isinstance(rates, list) or inr_raw is None:
        raise ValueError("Required bullion rates or INR conversion rate missing from API response.")

    inr = float(inr_raw)
    gold24 = _find_rate(rates, "gold", "999")
    gold239 = _find_rate(rates, "gold", "995")
    gold22 = _find_rate(rates, "gold", "916")
    gold18 = _find_rate(rates, "gold", "750")
    gold14 = _find_rate(rates, "gold", "585")
    silver = _find_rate(rates, "silver", "999")
    platinum = _find_rate(rates, "platinum", "999")

    if not all([gold24, gold22, gold18, silver, platinum]):
        raise ValueError("One or more required metal rates (gold 999/916/750, silver 999, platinum 999) are missing.")

    assert gold24 and gold22 and gold18 and silver and platinum

    report_date = str(data_obj.get("date") or "unknown-date")
    session = str(gold24.get("session") or "N/A")
    previous_date = str(gold24.get("previousDate") or "N/A")
    last_update_utc = str(exchange_payload.get("time_last_update_utc") or "N/A")
    source_name = f"market_report:{report_date}"

    gold_entries = [
        ("24 Karat Gold (999 purity)", gold24),
        *( [("23.9 Karat Gold (995 purity)", gold239)] if gold239 else [] ),
        ("22 Karat Gold (916 purity)", gold22),
        ("18 Karat Gold (750 purity)", gold18),
        *( [("14 Karat Gold (585 purity)", gold14)] if gold14 else [] ),
    ]
    gold_chunk_entries = [
        ("24K / 24 Karat Gold (999 purity)", gold24),
        *( [("23.9K / 23.9 Karat Gold (995 purity)", gold239)] if gold239 else [] ),
        ("22K / 22 Karat Gold (916 purity)", gold22),
        ("18K / 18 Karat Gold (750 purity)", gold18),
        *( [("14K / 14 Karat Gold (585 purity)", gold14)] if gold14 else [] ),
    ]

    formatted_report = "\n".join(
        [
            "==================================================",
            "             DAILY INDIA MARKET REPORT",
            "==================================================",
            f"REPORT DATE: {report_date}",
            f"BULLION SESSION: {session}",
            "",
            f"1 US Dollar (USD) = Rs. {inr:.4f} Indian Rupees (INR)",
            *[
                f"{label}: Rs. {format_indian_number(r['rupees'])} per 10g ({_movement_text(r['change'])})"
                for label, r in gold_entries
            ],
            f"Silver (999): Rs. {format_indian_number(silver['rupees'])} per 1kg ({_movement_text(silver['change'])})",
            f"Platinum (999): Rs. {format_indian_number(platinum['rupees'])} per 10g ({_movement_text(platinum['change'])})",
            f"Compared against previous date: {previous_date}",
            "Rates exclude 3% GST and jeweller making charges.",
            "==================================================",
        ]
    )

    header = f"Report Date: {report_date} | Bullion Session: {session} | Previous Comparison Date: {previous_date}"

    def _gold_block(label: str, rate: dict[str, Any]) -> str:
        rupees = float(rate["rupees"])
        per_gram = float(rate.get("perGram") or (rupees / 10))
        return "\n".join(
            [
                f"{label}:",
                f"- Price per 10 grams (IBJA benchmark rate): Rs. {format_indian_number(rupees)}",
                f"- Price per 1 gram: Rs. {format_indian_number(per_gram)}",
                f"- Price per 8 grams (1 sovereign / pavan): Rs. {format_indian_number(rupees * 0.8)}",
                f"- Daily Change (vs {rate.get('previousDate', previous_date)}): {_movement_text(rate['change'])}",
            ]
        )

    cross_lines: list[str] = []
    for code in _CURRENCY_CODES:
        val = conversion_rates.get(code)
        if val is not None and float(val) > 0:
            per_usd = float(val)
            in_inr = inr / per_usd
            cross_lines.append(f"- 1 {code} = Rs. {in_inr:.4f} INR (1 USD = {per_usd:.4f} {code})")

    silver_rupees = float(silver["rupees"])
    plat_rupees = float(platinum["rupees"])

    raw_docs = [
        (
            "gold_rates",
            "India Bullion and Jewellers Association (IBJA)",
            "\n".join(
                [
                    f"INDIA GOLD RATES & PRICES REPORT ({report_date})",
                    header,
                    "",
                    *[_gold_block(label, rate) + "\n" for label, rate in gold_chunk_entries],
                    "Note: IBJA benchmark gold rates exclude 3% GST and jeweller making charges.",
                ]
            ),
        ),
        (
            "silver_and_platinum_rates",
            "India Bullion and Jewellers Association (IBJA)",
            "\n".join(
                [
                    f"INDIA SILVER AND PLATINUM PRICES REPORT ({report_date})",
                    header,
                    "",
                    "999 Purity Silver:",
                    f"- Price per 1 kilogram (IBJA benchmark): Rs. {format_indian_number(silver_rupees)}",
                    f"- Price per 10 grams: Rs. {format_indian_number(silver_rupees / 100)}",
                    f"- Price per 1 gram: Rs. {format_indian_number(silver_rupees / 1000)}",
                    f"- Daily Change (vs {silver.get('previousDate', previous_date)}): {_movement_text(silver['change'])}",
                    "",
                    "999 Purity Platinum:",
                    f"- Price per 10 grams (IBJA benchmark): Rs. {format_indian_number(plat_rupees)}",
                    f"- Price per 1 gram: Rs. {format_indian_number(plat_rupees / 10)}",
                    f"- Daily Change (vs {platinum.get('previousDate', previous_date)}): {_movement_text(platinum['change'])}",
                    "",
                    "Note: IBJA benchmark silver and platinum rates exclude 3% GST and making charges.",
                ]
            ),
        ),
        (
            "currency_exchange_rates",
            "ExchangeRate-API",
            "\n".join(
                [
                    f"CURRENCY EXCHANGE RATES FOR INDIA ({report_date})",
                    f"Report Date: {report_date}",
                    f"ExchangeRate-API Last Update (UTC): {last_update_utc}",
                    "",
                    f"Primary Rate: 1 US Dollar (USD) = Rs. {inr:.4f} Indian Rupees (INR)",
                    f"Inverse Rate: 1 Indian Rupee (INR) = {1.0 / inr:.6f} US Dollars (USD)",
                    *(["", "Major Currencies Converted to INR & USD:", *cross_lines] if cross_lines else []),
                ]
            ),
        ),
        (
            "market_rules_and_sources",
            "IBJA & ExchangeRate-API",
            "\n".join(
                [
                    f"DAILY INDIA MARKET REPORT NOTES & SOURCES ({report_date})",
                    header,
                    "- Bullion rates for Gold, Silver (999), and Platinum (999) are IBJA benchmark rates.",
                    f"- Price changes are calculated against previous available IBJA rate date: {previous_date}.",
                    "- Quoted bullion prices exclude 3% GST and jeweller making charges.",
                    "- Bullion Source: India Bullion and Jewellers Association (IBJA).",
                    "- Currency Exchange Source: ExchangeRate-API (USD base).",
                ]
            ),
        ),
        (
            "daily_market_summary",
            "IBJA & ExchangeRate-API",
            "\n".join(
                [
                    f"FULL DAILY INDIA MARKET RATES SUMMARY ({report_date})",
                    header,
                    f"1 USD = Rs. {inr:.4f} INR",
                    *[
                        f"{label}: Rs. {format_indian_number(r['rupees'])} per 10g ({_movement_text(r['change'])})"
                        for label, r in gold_chunk_entries
                    ],
                    f"Silver (999): Rs. {format_indian_number(silver['rupees'])} per 1kg ({_movement_text(silver['change'])})",
                    f"Platinum (999): Rs. {format_indian_number(platinum['rupees'])} per 10g ({_movement_text(platinum['change'])})",
                    "Rates exclude 3% GST and making charges.",
                ]
            ),
        ),
    ]

    chunks = [
        DocumentChunk(
            chunk_id=f"market:{report_date}:{category}:{idx}",
            source_type="market_report",
            source_name=source_name,
            category=category,
            text=text,
            metadata={
                "report_date": report_date,
                "session": session,
                "previous_date": previous_date,
                "source": source_label,
            },
        )
        for idx, (category, source_label, text) in enumerate(raw_docs, start=1)
    ]
    return formatted_report, chunks
