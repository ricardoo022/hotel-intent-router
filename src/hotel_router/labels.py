"""The 23 intents the router predicts, and the map from Bitext's 25.

Decisions (docs/data-audit.md):
- B3: `search_hotel` is merged into `book_hotel` (the two overlap).
- B4 then merge (2026-11-21): `add_night` (adding nights, guests or rooms) is merged
  into `change_hotel_reservation`; an extension reads as both (B2 blind check).
"""

BITEXT_INTENTS: tuple[str, ...] = (
    "add_night",
    "book_hotel",
    "book_parking_space",
    "bring_pets",
    "cancel_hotel_reservation",
    "cancellation_fees",
    "change_hotel_reservation",
    "check_hotel_facilities",
    "check_hotel_offers",
    "check_hotel_prices",
    "check_hotel_reservation",
    "check_in",
    "check_menu",
    "check_out",
    "customer_service",
    "file_complaint",
    "get_refund",
    "host_event",
    "human_agent",
    "invoices",
    "leave_review",
    "redeem_points",
    "search_hotel",
    "shuttle_service",
    "store_luggage",
)

RELABEL: dict[str, str] = {
    "search_hotel": "book_hotel",
    "add_night": "change_hotel_reservation",
}

INTENTS: tuple[str, ...] = tuple(sorted({RELABEL.get(name, name) for name in BITEXT_INTENTS}))


def to_intent(bitext_intent: str) -> str:
    """Map a Bitext intent to one of our 23. Unknown names stop the pipeline."""
    if bitext_intent not in BITEXT_INTENTS:
        raise ValueError(f"Unknown Bitext intent: {bitext_intent!r}")
    return RELABEL.get(bitext_intent, bitext_intent)
