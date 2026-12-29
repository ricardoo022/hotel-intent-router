# Labelling guide + test set spec

One definition per intent, based on what Bitext actually contains (10 real examples read per intent), not on the intent names.
Used for two things: writing the validation/test messages and their labels, and the blind label check.

**Rule for every message:** label = what the guest wants the hotel to **do or tell them right now**. If two intents fit, use the boundary notes. If none fits, the message is **off-list**.

## The 23 intents

Changes vs Bitext: `search_hotel` merged into `book_hotel` (B3), `add_night` renamed `add_to_reservation` (B4), then merged into `change_hotel_reservation` (2026-11-21: an extension reads as both).

### Reservations
| Intent | Definition | Example | Not this |
|---|---|---|---|
| `book_hotel` | Find, look for or book a new hotel stay | "Need a double room in Lisbon for 12–14 March" | Changing an existing booking → `change_hotel_reservation` |
| `change_hotel_reservation` | Modify an existing booking: dates, room, details, or add nights, guests, children, beds or rooms | "Can I move my booking to next weekend?" / "Can I add my sister to our booking?" | — |
| `cancel_hotel_reservation` | Cancel an existing booking | "Please cancel my stay, my flight got cancelled" | Asking only what cancelling costs → `cancellation_fees` |
| `check_hotel_reservation` | See or confirm details of an existing booking | "Can you confirm my booking under Silva?" | — |
| `cancellation_fees` | Ask about cancellation / early termination fees or policy | "Is there a fee if I cancel 2 days before?" | Actually cancelling → `cancel_hotel_reservation` |

### Prices and offers
| Intent | Definition | Example | Not this |
|---|---|---|---|
| `check_hotel_prices` | Ask regular room / hotel prices | "How much is a double room per night?" | Deals, discounts, promotions → `check_hotel_offers` |
| `check_hotel_offers` | Ask about deals, offers, promotions, packages | "Any special offers for a weekend stay?" | Plain price → `check_hotel_prices` |
| `redeem_points` | Use loyalty / reward points | "Can I pay part of the stay with my points?" | — |

### Arrival and departure
| Intent | Definition | Example | Not this |
|---|---|---|---|
| `check_in` | Check in, check-in info or times, early check-in | "Can we check in at 10am?" | Storing bags before check-in → `store_luggage` |
| `check_out` | Check out, check-out info or times, late check-out | "Could we leave the room at 2pm instead of 12?" | Storing bags after check-out → `store_luggage` |
| `store_luggage` | Leave or collect luggage before check-in / after check-out | "Can we leave our bags at reception after checkout?" | — |
| `shuttle_service` | Book or ask about a transfer / shuttle (airport, station) | "Do you have a shuttle from the airport?" | Parking → `book_parking_space` |
| `book_parking_space` | Book or ask about parking at the hotel | "Is there parking for 2 cars?" | — |
| `bring_pets` | Bring pets, pet policy | "Can we bring our small dog?" | — |

### Hotel services and info
| Intent | Definition | Example | Not this |
|---|---|---|---|
| `check_hotel_facilities` | Ask what facilities, amenities or services the hotel / room has | "Does the room have a kettle?" / "Do you have a gym?" | Something broken → off-list |
| `check_menu` | See the hotel menu / what food is served | "What's on the dinner menu tonight?" | Ordering food to the room → off-list |
| `host_event` | Organise an event, party or meeting at the hotel | "We'd like to host a 40-person birthday dinner" | — |

### Money after the stay
| Intent | Definition | Example | Not this |
|---|---|---|---|
| `invoices` | Get, see or download a bill / invoice | "I need the invoice with my company VAT number" | — |
| `get_refund` | Get money back | "Still waiting for the refund for my cancelled room" | — |

### Feedback and contact
| Intent | Definition | Example | Not this |
|---|---|---|---|
| `file_complaint` | Make a formal complaint about the hotel, room or staff | "I want to file a complaint about how the staff treated us" | Reporting a broken item to get it fixed → off-list |
| `leave_review` | Leave a review / opinion | "Where can I leave a review? Loved the stay" | — |
| `customer_service` | Contact customer service / support (call, email, talk) | "What's your customer support email?" | Just "a person / human" → `human_agent` |
| `human_agent` | Talk to a human / person / agent, often after the bot fails | "I don't understand, let me talk to a real person" | Named "customer service" → `customer_service` |

## Off-list (not one of the 23)

Real hotel requests with no matching intent. The model has no class for these; they test the **confidence threshold** (should go to reception).

Examples of kinds: order room service · report something broken (TV, AC, wifi, shower) · housekeeping / towels / cleaning · lost or stolen items · book a restaurant table or spa treatment · local tips (pharmacy, taxis, sightseeing) · noise complaints to fix now · wake-up calls.

## Test set spec

### Parts
| Part | Size | Purpose |
|---|---|---|
| Validation | 10 per intent (230) + 50 off-list | Choose the confidence threshold, calibrate |
| Test | 20 per intent (460, probes included) + 100 off-list | Main score; touched once at the end |
| Probes (B5) | ~15 for validation, ~30 for test, own files | Shortcut words used with another intent, e.g. "my dates changed, can I **move** my booking?" → `change_hotel_reservation` |

Validation and test generated in **separate batches** with different kinds of off-list requests where possible.

### Variety rules (each batch must cover)
- Length: very short ("late checkout?") to long multi-sentence messages with context.
- Details Bitext lacks: numbers, dates, times, names, room numbers, prices.
- Tone: polite, rushed, annoyed, casual; some typos and lowercase.
- Indirect phrasing: the intent is implied ("our flight lands at 7am, the room won't be ready, right?" → `check_in`).
- No templates, as different as possible: no opening (first three words) used by more than 2 messages; within-set similarity must be lower than Bitext's.

### Checks before a set is accepted
1. **Not Bitext-like:** no message ≥ 0.9 similar (char 3–5-gram cosine) to any Bitext row.
2. **No overlap:** no validation message ≥ 0.9 similar to a test message.
3. **No internal near-copies:** same rule within each set.

   For checks 1–3, "similar" means the plain score **or** the score with every word Bitext never uses removed (audit 2026-11-21, X1). Every message whose closest Bitext row is 0.8–0.9 is also read by hand and rewritten if it reads like Bitext.
4. **Blind label check:** a fresh agent labels 50 messages per set from this guide only; agreement reported, every disagreement settled against the guide.
5. **Source recorded:** who wrote the messages, once in the data report.

### Known limitation
Generated by Claude. If the later LLM comparison uses Claude, state this in the post: the test set was written by the same model family.
