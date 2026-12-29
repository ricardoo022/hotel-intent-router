"""How similar two messages are, robust to typos (data-audit B1).

Character 3-5-grams within words, TF-IDF weighted, cosine similarity.
Settings copied from notebook 01 (cell 14), where the 0.9 threshold was chosen:
changing them moves what 0.9 means.

Fit ONE model on the 25,000 Bitext messages and use it for near-copy removal
and every leakage check. Refitting on other texts shifts scores around 0.9.
"""

import re
import unicodedata
from collections.abc import Iterable

from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

THRESHOLD = 0.9

_NOT_LETTER_OR_DIGIT = re.compile(r"[^a-z0-9]+")


def normalize(text: str) -> str:
    """Lowercase, strip accents (é -> e), every other non a-z/0-9 run -> one space."""
    decomposed = unicodedata.normalize("NFKD", text)
    no_accents = "".join(c for c in decomposed if not unicodedata.combining(c))
    return _NOT_LETTER_OR_DIGIT.sub(" ", no_accents.lower()).strip()


class SimilarityModel:
    def __init__(self) -> None:
        self._vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)

    def fit(self, texts: Iterable[str]) -> "SimilarityModel":
        self._vectorizer.fit([normalize(t) for t in texts])
        return self

    def transform(self, texts: Iterable[str]) -> csr_matrix:
        """One row per text, length 1, so row @ row.T is the cosine similarity."""
        return self._vectorizer.transform([normalize(t) for t in texts])

    def similarity(self, a: str, b: str) -> float:
        x = self.transform([a, b])
        return float((x[0] @ x[1].T).toarray()[0, 0])
