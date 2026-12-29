"""Download the raw datasets into data/raw/.

- Bitext Hospitality (train + easy test): Hugging Face, CDLA-Sharing 1.0
- NLU++ Hotels (hard test): PolyAI GitHub, CC BY 4.0

Usage: uv run python scripts/01_download_data.py
"""

from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

BITEXT_URL = (
    "https://huggingface.co/datasets/bitext/Bitext-hospitality-llm-chatbot-training-dataset"
    "/resolve/main/bitext-hospitality-llm-chatbot-training-dataset.csv"
)
NLUPP_BASE = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/nlupp/data"


def fetch(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"skip  {dest.relative_to(ROOT)}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(url, dest)
    print(f"saved {dest.relative_to(ROOT)}")


def main() -> None:
    fetch(BITEXT_URL, RAW / "bitext" / "bitext_hospitality.csv")
    fetch(f"{NLUPP_BASE}/ontology.json", RAW / "nlupp" / "ontology.json")
    for i in range(20):
        fetch(f"{NLUPP_BASE}/hotels/fold{i}.json", RAW / "nlupp" / "hotels" / f"fold{i}.json")


if __name__ == "__main__":
    main()
