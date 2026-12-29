"""Input validation for the routing service."""

MAX_MESSAGE_LEN = 10_000


def validate_message(text: str, max_len: int = MAX_MESSAGE_LEN) -> None:
    """Raise ValueError (message safe for an HTTP 400) if the text is unusable."""
    if not text.strip():
        raise ValueError("message cannot be empty")
    if len(text) > max_len:
        raise ValueError(f"message exceeds maximum length of {max_len}")
