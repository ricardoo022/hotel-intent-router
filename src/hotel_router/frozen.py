# ruff: noqa: E501
"""Frozen choices for the M4 test run (M4 B2). E1 applies these and never refits.

Source of every value: docs/data-audit.md, entry "M4 B2: freeze commit".
"""

from dataclasses import dataclass

_LLM_PROMPT = """You route a hotel guest's message to one action.

Rule: the label is what the guest wants the hotel to do or tell them right now. If two intents fit, use the "Not this" notes.

Intents:

Reservations
- book_hotel: find, look for or book a new hotel stay. Example: "Need a double room in Lisbon for 12–14 March". Not this: changing an existing booking is change_hotel_reservation.
- change_hotel_reservation: modify an existing booking (dates, room, details, or add nights, guests, children, beds or rooms). Examples: "Can I move my booking to next weekend?", "Can I add my sister to our booking?"
- cancel_hotel_reservation: cancel an existing booking. Example: "Please cancel my stay, my flight got cancelled". Not this: asking only what cancelling costs is cancellation_fees.
- check_hotel_reservation: see or confirm details of an existing booking. Example: "Can you confirm my booking under Silva?"
- cancellation_fees: ask about cancellation or early termination fees or policy. Example: "Is there a fee if I cancel 2 days before?" Not this: actually cancelling is cancel_hotel_reservation.

Prices and offers
- check_hotel_prices: ask regular room or hotel prices. Example: "How much is a double room per night?" Not this: deals, discounts and promotions are check_hotel_offers.
- check_hotel_offers: ask about deals, offers, promotions, packages. Example: "Any special offers for a weekend stay?" Not this: a plain price is check_hotel_prices.
- redeem_points: use loyalty or reward points. Example: "Can I pay part of the stay with my points?"

Arrival and departure
- check_in: check in, check-in information or times, early check-in. Example: "Can we check in at 10am?" Not this: storing bags before check-in is store_luggage.
- check_out: check out, check-out information or times, late check-out. Example: "Could we leave the room at 2pm instead of 12?" Not this: storing bags after check-out is store_luggage.
- store_luggage: leave or collect luggage before check-in or after check-out. Example: "Can we leave our bags at reception after checkout?"
- shuttle_service: book or ask about a transfer or shuttle (airport, station). Example: "Do you have a shuttle from the airport?" Not this: parking is book_parking_space.
- book_parking_space: book or ask about parking at the hotel. Example: "Is there parking for 2 cars?"
- bring_pets: bring pets, pet policy. Example: "Can we bring our small dog?"

Hotel services and information
- check_hotel_facilities: ask what facilities, amenities or services the hotel or room has. Examples: "Does the room have a kettle?", "Do you have a gym?"
- check_menu: see the hotel menu or what food is served. Example: "What's on the dinner menu tonight?"
- host_event: organise an event, party or meeting at the hotel. Example: "We'd like to host a 40-person birthday dinner"

Money after the stay
- invoices: get, see or download a bill or invoice. Example: "I need the invoice with my company VAT number"
- get_refund: get money back. Example: "Still waiting for the refund for my cancelled room"

Feedback and contact
- file_complaint: make a formal complaint about the hotel, room or staff. Example: "I want to file a complaint about how the staff treated us"
- leave_review: leave a review or opinion. Example: "Where can I leave a review? Loved the stay"
- customer_service: contact customer service or support (call, email, talk). Example: "What's your customer support email?" Not this: asking only for a person or a human is human_agent.
- human_agent: talk to a human, a person or an agent, often after the bot fails. Example: "I don't understand, let me talk to a real person" Not this: naming "customer service" is customer_service.

Answer with the one intent that fits the guest's message best."""


@dataclass(frozen=True)
class M4Frozen:
    distilbert_model_path: str
    distilbert_weights_sha256: str
    temperature_t: float
    distilbert_threshold: float
    baseline_threshold: float
    ece_bins_equal_mass: int
    ece_bins_equal_width: int
    bootstrap_seed: int
    bootstrap_resamples: int
    metric_code_sha: str
    scoring_script_sha: str
    predictions_columns: tuple[str, ...]
    llm_model: str
    llm_prompt: str
    llm_request_type: str
    test_file_sha_bitext: str
    test_file_sha_synthetic: str
    test_file_sha_probes: str


frozen = M4Frozen(
    distilbert_model_path="models/distilbert_varied_seed42/",
    distilbert_weights_sha256="99b083cc2079d5464fe92ad9648c5ee8dbdbd9e656d98059a28bc60900be950f",
    temperature_t=1.037444,
    distilbert_threshold=0.439642,
    baseline_threshold=0.085905,
    ece_bins_equal_mass=10,
    ece_bins_equal_width=15,
    bootstrap_seed=42,
    bootstrap_resamples=2000,
    metric_code_sha="fc98170",
    scoring_script_sha="4e49452",
    predictions_columns=(
        "text",
        "gold",
        "predicted",
        "confidence",
        "set",
        "shortcut",
        "seed",
    ),
    llm_model="google/gemini-3.8-flash",
    llm_prompt=_LLM_PROMPT,
    llm_request_type="structured output with Pydantic, temperature 0",
    test_file_sha_bitext="a9981d24c56f0dcbfab1167dcefbba52572e3d2a4bf13c1071dd6a891c928f57",
    test_file_sha_synthetic="dd4c63161acff24cc5a4b26ec88dd04c6a66bf8888c807b1670213ccb59dde26",
    test_file_sha_probes="e712d08ff38df6887e20fc8919ac19865a428b6033f8ac04b6892712fe94f960",
)
