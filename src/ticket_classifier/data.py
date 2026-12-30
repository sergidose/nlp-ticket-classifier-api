"""Messages to learn from: your own CSV files, or the public example.

The example is Banking77: 13,083 real customer messages in 77 intents (Casanueva et al., 2020,
CC BY 4.0).
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

COMMIT = "57ec275d8078af65b7731c2a98be812d844a6d6b"
URL = f"https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/{COMMIT}/banking_data"
SHA256 = {
    "train": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
}


MIN_EXAMPLES = 10


class DataError(ValueError):
    """The data cannot be used. The message is meant for the user."""


def download(folder: Path) -> None:
    """Fetch a fixed version of the dataset and check that it is the expected one."""
    folder.mkdir(parents=True, exist_ok=True)
    for split, expected in SHA256.items():
        target = folder / f"{split}.csv"
        if target.exists() and _sha256(target.read_bytes()) == expected:
            continue
        with urllib.request.urlopen(f"{URL}/{split}.csv", timeout=60) as response:  # noqa: S310
            content = response.read()
        if _sha256(content) != expected:
            raise DataError(f"{split}.csv does not match the expected checksum")
        target.write_bytes(content)


def load(
    train_file: Path, test_file: Path | None, text: str = "text", label: str = "category"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return train and test, without repeated messages and with columns text and category.

    Without a test file, 20% of the messages are kept apart for testing. A message that is in both
    sets, even with other punctuation, leaves train: the score must not reward memory.
    """
    train = _read(train_file, text, label)
    train = train[~_normalise(train["text"]).duplicated()]
    counts = train["category"].value_counts()
    small = counts[counts < MIN_EXAMPLES]
    if len(small):
        listed = ", ".join(f"{name} ({n})" for name, n in small.head(10).items())
        raise DataError(f"these categories have fewer than {MIN_EXAMPLES} messages: {listed}")
    if len(counts) < 2:
        raise DataError("at least two categories are needed")
    if test_file is None:
        train, test = train_test_split(
            train, test_size=0.2, random_state=7, stratify=train["category"]
        )
    else:
        test = _read(test_file, text, label)
        unknown = set(test["category"]) - set(counts.index)
        if unknown:
            raise DataError(f"categories only in the test file: {', '.join(sorted(unknown)[:10])}")
        train = train[~_normalise(train["text"]).isin(set(_normalise(test["text"])))]
    return train.reset_index(drop=True), test.reset_index(drop=True)


def _read(path: Path, text: str, label: str) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    absent = [name for name in (text, label) if name not in frame]
    if absent:
        raise DataError(f"{path.name} has no column {', '.join(absent)}: {list(frame.columns)}")
    result = pd.DataFrame({"text": frame[text].str.strip(), "category": frame[label].str.strip()})
    return result[(result["text"] != "") & (result["category"] != "")]


def _normalise(text: pd.Series[str]) -> pd.Series[str]:
    return text.str.lower().str.replace(r"\W+", " ", regex=True).str.strip()


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()
