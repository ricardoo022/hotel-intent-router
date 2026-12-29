"""The 23 pretend hotel actions, reception, and the versioned LLM prompt (M7 B3)."""

from pathlib import Path

from hotel_router.labels import INTENTS

ROOT = Path(__file__).resolve().parents[2]
PROMPT_VERSION = "v1"
PROMPT_PATH = ROOT / "configs" / f"llm_prompt_none_{PROMPT_VERSION}.txt"

RECEPTION = "reception"
NONE_ANSWER = "none_of_these"

# Pretend actions: each one only says what the hotel system would do.
ACTIONS: dict[str, str] = {
    "book_hotel": "Would open a new-stay search and booking form.",
    "change_hotel_reservation": "Would open the guest's booking to change dates, room or guests.",
    "cancel_hotel_reservation": "Would start cancelling the guest's booking.",
    "check_hotel_reservation": "Would look up the guest's booking and read back its details.",
    "cancellation_fees": "Would explain the cancellation fees and policy.",
    "check_hotel_prices": "Would quote regular room prices.",
    "check_hotel_offers": "Would list current deals, offers and packages.",
    "redeem_points": "Would start paying with loyalty points.",
    "check_in": "Would give check-in times and arrange early check-in.",
    "check_out": "Would give check-out times and arrange late check-out.",
    "store_luggage": "Would arrange luggage storage at reception.",
    "shuttle_service": "Would book or describe the airport or station shuttle.",
    "book_parking_space": "Would book or describe parking at the hotel.",
    "bring_pets": "Would explain the pet policy.",
    "check_hotel_facilities": "Would list the hotel and room facilities.",
    "check_menu": "Would show the hotel menu.",
    "host_event": "Would start an event or meeting enquiry.",
    "invoices": "Would find and send the invoice.",
    "get_refund": "Would start a refund request.",
    "file_complaint": "Would open a formal complaint.",
    "leave_review": "Would send the link to leave a review.",
    "customer_service": "Would give the customer service contact details.",
    "human_agent": "Would hand the guest to a human agent.",
}
assert set(ACTIONS) == set(INTENTS)

RECEPTION_ACTION = "Would hand the message to the reception desk."


def load_prompt(path: Path = PROMPT_PATH) -> str:
    """The versioned LLM prompt, exactly as stored (no trailing-newline edits)."""
    return Path(path).read_text(encoding="utf-8")
