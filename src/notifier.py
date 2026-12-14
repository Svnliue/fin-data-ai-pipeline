import os
import requests
from logger import get_logger

log = get_logger("notifier")
TELEGRAM_MAX_CHARS = 3900


def split_telegram_message(text: str, max_len: int = TELEGRAM_MAX_CHARS) -> list[str]:
    """Uzun Telegram mesajlarini 4096 karakter sinirini asmadan satir sinirindan boler."""
    if not text:
        return []
    if len(text) <= max_len:
        return [text]
    chunks: list[str] = []
    current: list[str] = []
    cur_len = 0
    for line in text.splitlines():
        add_len = len(line) + (1 if current else 0)
        if current and cur_len + add_len > max_len:
            chunks.append("\n".join(current))
            current = [line]
            cur_len = len(line)
        elif len(line) > max_len:
            if current:
                chunks.append("\n".join(current))
                current, cur_len = [], 0
            for i in range(0, len(line), max_len):
                chunks.append(line[i:i + max_len])
        else:
            current.append(line)
            cur_len += add_len
    if current:
        chunks.append("\n".join(current))
    return chunks


def format_report_message(report: dict) -> str:
    macro = report.get("macro", {})
    cap = report.get("capital", {})
    held = report.get("portfolio", [])
    radar = report.get("radar", [])
    warnings = report.get("warnings") or []

    macro_status = "BOGA (SMA200 Ustu)" if macro.get("is_bull") else "AYI (SMA200 Alti)"
    lines = [
        "ALPHA ENGINE v5.2.0 RAPORU",
        f"Makro Rejim [QQQ]: ${macro.get('close', 0.0):.2f} vs SMA-200 ${macro.get('sma_200', 0.0):.2f} -> {macro_status}",
        (
            f"Sermaye: Efektif ${cap.get('effective_capital', 0.0):,.2f} "
            f"(Realized: ${cap.get('realized_pnl', 0.0):+,.2f}) | "
            f"Serbest Nakit: ${cap.get('available_cash', 0.0):,.2f} | "
            f"Pozisyon: {cap.get('open_positions', 0)}/{cap.get('max_positions', 3)}"
        ),
    ]

    # Acil aksiyon ozeti: pozisyon cikisi / kismi kar al veya yeni AL sinyali
    urgent: list[str] = []
    for item in held:
        code = item.get("decision_code") or ""
        dec = str(item.get("decision", ""))
        if code in ("EXIT", "PARTIAL_EXIT") or dec.startswith(("POZİSYONU KAPAT", "KÂR AL", "KISMİ KÂR AL")):
            risk = item.get("risk") or {}
            extra = f" | Yeni Stop Önerisi: ${risk['breakeven_stop']:.2f}" if risk.get("breakeven_stop") else ""
            urgent.append(f"• {item.get('symbol')}: {dec} (Fiyat: ${item.get('close', 0.0):.2f}{extra})")
    for item in radar:
        dec = str(item.get("decision", ""))
        hctx = item.get("history_context") or {}
        if dec.startswith(("AL", "GÜÇLÜ AL")):
            tag = f"[{hctx.get('status_label')}] " if hctx.get("status_label") else ""
            risk = item.get("risk") or {}
            urgent.append(
                f"• {tag}{item.get('symbol')}: {dec} @ ${item.get('close', 0.0):.2f} | "
                f"Lot: {risk.get('shares', 0)} (~${risk.get('position_usd', 0.0):.0f}) | "
                f"SL: ${risk.get('stop_loss', 0.0):.2f} | TP1: ${risk.get('partial_tp', 0.0):.2f} | TP2: ${risk.get('take_profit', 0.0):.2f}"
            )

    if urgent:
        lines.append("")
        lines.append("🚨 BUGUNUN AKSIYONLARI:")
        lines.extend(urgent)

    lines.append("")
    lines.append("ACIK POZISYONLARIM:")
    if not held:
        lines.append("- Acik pozisyon yok.")
    else:
        for item in held:
            risk = item.get("risk") or {}
            hctx = item.get("history_context") or {}
            status_note = f" [{hctx['status_label']}]" if hctx.get("status_label") else ""
            lines.append(
                f"- {item.get('symbol')}{status_note}: {item.get('decision')} | "
                f"Fiyat: ${item.get('close', 0.0):.2f} | PnL: {risk.get('pnl_pct', 0.0):+.2f}% | "
                f"SL: ${risk.get('stop_loss', 0.0):.2f} | TP1: ${risk.get('partial_tp', 0.0):.2f}"
            )
            top_news = item.get("top_news") or []
            if top_news:
                n0 = top_news[0]
                nsc = f" ({n0['score']:+.2f})" if n0.get("score") is not None else ""
                lines.append(f"  Haber: {n0.get('title', '')[:90]}{nsc}")

    actionable = [r for r in radar if str(r.get("decision", "")).startswith(("AL", "GÜÇLÜ AL", "BEKLE (KİLİTLİ"))]
    lines.append("")
    lines.append("RADAR (ONEMLI SINYALLER):")
    if not actionable:
        lines.append("- Yeni giris veya kilitli sinyal yok.")
    else:
        for r in actionable:
            risk = r.get("risk") or {}
            hctx = r.get("history_context") or {}
            dec = str(r.get("decision", ""))
            tag = f" | {hctx['status_label']}" if hctx.get("status_label") else ""
            lines.append(
                f"- {r.get('symbol')} [{r.get('asset_type')}]: {dec} (Skor: {r.get('score', 0.0):+.2f}{tag})"
            )
            if dec.startswith(("AL", "GÜÇLÜ AL")):
                lines.append(
                    f"  Plan -> Fiyat: ${r.get('close', 0.0):.2f} | SL: ${risk.get('stop_loss', 0.0):.2f} | "
                    f"TP1: ${risk.get('partial_tp', 0.0):.2f} | TP2: ${risk.get('take_profit', 0.0):.2f} | "
                    f"Lot: {risk.get('shares', 0)} (~${risk.get('position_usd', 0.0):.0f})"
                )
            top_news = r.get("top_news") or []
            if top_news:
                n0 = top_news[0]
                nsc = f" ({n0['score']:+.2f})" if n0.get("score") is not None else ""
                lines.append(f"  Haber: {n0.get('title', '')[:90]}{nsc}")

    macro_news = macro.get("headlines") or []
    if macro_news:
        lines.append("")
        lines.append("MAKRO HABERLER (QQQ):")
        for h in macro_news[:2]:
            nsc = f" ({h['score']:+.2f})" if h.get("score") is not None else ""
            lines.append(f"- {h.get('title', '')[:95]}{nsc}")

    if warnings:
        lines.append("")
        lines.append("UYARILAR:")
        for w in warnings:
            lines.append(f"- {w}")

    return "\n".join(lines)


def send_telegram_message(text: str) -> bool:
    token = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (os.getenv("TELEGRAM_CHAT_ID") or "").strip()
    if not token or not chat_id:
        log.info("Telegram ayarlari (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID) yapilandirilmamis, bildirim atlandi.")
        return False

    chunks = split_telegram_message(text)
    if not chunks:
        return False
    try:
        for idx, chunk in enumerate(chunks, 1):
            prefix = f"[{idx}/{len(chunks)}]\n" if len(chunks) > 1 else ""
            resp = requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={"chat_id": chat_id, "text": prefix + chunk},
                timeout=10,
            )
            resp.raise_for_status()
        log.info(f"Telegram bildirimi basariyla gonderildi ({len(chunks)} parca).")
        return True
    except Exception as exc:
        log.error(f"Telegram bildirimi gonderilemedi: {exc}")
        return False


def notify_report(report: dict) -> bool:
    msg = format_report_message(report)
    return send_telegram_message(msg)


def format_alert_message(report: dict) -> str:
    return format_report_message(report)


def send_telegram_alert(payload) -> bool:
    if isinstance(payload, dict):
        return send_telegram_message(format_report_message(payload))
    return send_telegram_message(str(payload))
