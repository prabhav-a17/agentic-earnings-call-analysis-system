"""Which topics analysts pressed on, call by call, and how often those questions were dodged."""

from earnings_signal.review.schema import Exchange, PressureCell
from earnings_signal.review.topics import TOPIC_LABELS


def pressure_cells(calls: list[tuple[dict, list[Exchange]]]) -> tuple[list[PressureCell], list[dict]]:
    """``calls`` = [(call meta, exchanges)] already limited to calls on or before the report's date."""
    ordered = sorted(calls, key=lambda item: item[0]["call_date"])
    cells: list[PressureCell] = []
    columns: list[dict] = []
    for meta, exchanges in ordered:
        columns.append({"call_id": meta["call_id"], "fiscal_quarter": meta["fiscal_quarter"],
                        "call_date": meta["call_date"], "questions": len(exchanges)})
        for topic in TOPIC_LABELS:
            tagged = [exchange for exchange in exchanges if topic in exchange.topics]
            if not tagged:
                continue
            cells.append(PressureCell(topic=topic, call_id=meta["call_id"], fiscal_quarter=meta["fiscal_quarter"],
                                      questions=len(tagged),
                                      partial=sum(exchange.verdict == "partial" for exchange in tagged),
                                      deflected=sum(exchange.verdict == "deflected" for exchange in tagged)))
    return cells, columns
