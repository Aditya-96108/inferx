from collections import Counter
from difflib import SequenceMatcher
from hashlib import sha256
from pathlib import Path

from experiments.evaluate import Example
from inferx.classifiers_v2 import OUTCOMES, normalize

DATA = Path("data/classification-v2")


def load_rows(path: Path) -> tuple[list[Example], str]:
    raw = path.read_bytes()
    rows = [Example.model_validate_json(line) for line in raw.splitlines()]
    counts = Counter(row.label for row in rows)
    if set(counts) != set(OUTCOMES) or len(set(counts.values())) != 1:
        raise ValueError(f"Expected balanced support for every outcome in {path.name}")
    if any(not row.id.strip() or not row.group.strip() for row in rows):
        raise ValueError(f"Empty example ID or group in {path.name}")
    if len({row.id for row in rows}) != len(rows):
        raise ValueError(f"Duplicate ID in {path.name}")
    if len({normalize(row.message) for row in rows}) != len(rows):
        raise ValueError(f"Duplicate normalized message in {path.name}")
    return rows, sha256(raw).hexdigest()


def check_disjoint(train: list[Example], test: list[Example]) -> None:
    if {row.group for row in train} & {row.group for row in test}:
        raise ValueError("Group overlap between training and evaluation")
    if {row.id for row in train} & {row.id for row in test}:
        raise ValueError("Example ID overlap between training and evaluation")
    development = [(row.id, normalize(row.message)) for row in train]
    for row in test:
        sample = normalize(row.message)
        for row_id, text in development:
            similarity = SequenceMatcher(None, sample, text, autojunk=False)
            if sample == text or (
                min(len(sample), len(text)) >= 16
                and similarity.quick_ratio() >= 0.84
                and similarity.ratio() >= 0.84
            ):
                raise ValueError(f"Cross-split duplicate or near duplicate: {row_id}, {row.id}")
