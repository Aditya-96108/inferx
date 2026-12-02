import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path
from urllib.request import urlopen

from pydantic import BaseModel, ConfigDict, Field, field_validator

from experiments.evaluate import Example
from inferx.classifiers_v2 import OUTCOMES, normalize

SEED = 109
RAW = Path("data/raw/cx003b")
OUT = Path("data/processed/classification-v3")
RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}
REVIEW = Path("data/classification-v3/review-challenges.jsonl")
WORD = re.compile(r"\w+")
SPACE = re.compile(r"\s+")
NUMBER = re.compile(r"\d+")
LICENSES = {
    "banking": "CC-BY-4.0",
    "gsm8k": "MIT",
    "mbpp": "CC-BY-4.0",
    "clinc": "Upstream CLINC LICENSE",
    "synthetic-v2": "MIT",
    "synthetic-v3": "MIT",
}

# Publisher revision, relative location, downloaded filename and observed SHA-256.
SOURCES = (
    (
        "clinc/oos-eval",
        "828f8093932c8fe6ca7936c3d2e52903b1c523de",
        "data/data_full.json",
        "clinc-data_full.json",
        "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0",
    ),
    (
        "clinc/oos-eval",
        "828f8093932c8fe6ca7936c3d2e52903b1c523de",
        "data/domains.json",
        "clinc-domains.json",
        "b947b579d3b8e74b06f93b01083d8efaff2888b43a3e362533bd88a6e1211b3a",
    ),
    (
        "PolyAI-LDN/task-specific-datasets",
        "57ec275d8078af65b7731c2a98be812d844a6d6b",
        "banking_data/train.csv",
        "banking-train.csv",
        "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    ),
    (
        "PolyAI-LDN/task-specific-datasets",
        "57ec275d8078af65b7731c2a98be812d844a6d6b",
        "banking_data/test.csv",
        "banking-test.csv",
        "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
    ),
    (
        "openai/grade-school-math",
        "3101c7d5072418e28b9008a6636bde82a006892c",
        "grade_school_math/data/train.jsonl",
        "gsm8k-train.jsonl",
        "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
    ),
    (
        "openai/grade-school-math",
        "3101c7d5072418e28b9008a6636bde82a006892c",
        "grade_school_math/data/test.jsonl",
        "gsm8k-test.jsonl",
        "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
    ),
    (
        "google-research/google-research",
        "3f50d68e50ea49b01f476b4ff77fa473168a9dd7",
        "mbpp/sanitized-mbpp.json",
        "mbpp-sanitized-mbpp.json",
        "ca95deaa9a01ef0a6f439f88bcf0dd3db3563d22f22aad6cae04ebb9a8d8c8e9",
    ),
)


class Row(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str = Field(min_length=1)
    group: str = Field(min_length=1)
    source: str
    original_label: str
    label: str
    message: str = Field(min_length=1, max_length=8000)
    recent_context: list[str] = Field(default_factory=list, max_length=8)

    @field_validator("label")
    @classmethod
    def outcome(cls, label: str) -> str:
        if label not in OUTCOMES:
            raise ValueError("Unsupported outcome")
        return label


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def key(value: str) -> str:
    return digest(f"{SEED}:{value}".encode())


def acquire() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for repo, revision, upstream, local, sha in SOURCES:
        path = RAW / local
        if path.exists() and digest(path.read_bytes()) == sha:
            continue
        url = f"https://raw.githubusercontent.com/{repo}/{revision}/{upstream}"
        with urlopen(url, timeout=30) as response:
            raw = response.read(15_000_001)
        if len(raw) > 15_000_000 or digest(raw) != sha:
            raise ValueError(f"Publisher checksum or size mismatch for {local}")
        path.write_bytes(raw)


def source_bytes(local: str) -> bytes:
    raw = (RAW / local).read_bytes()
    expected = next(sha for _, _, _, filename, sha in SOURCES if filename == local)
    if digest(raw) != expected:
        raise ValueError(f"Checksum mismatch for {local}")
    return raw


def row(source: str, index: str, label: str, message: str, original: str, group: str) -> Row:
    return Row(
        id=f"{source}:{index}",
        group=f"{source}:{group}",
        source=source,
        label=label,
        original_label=original,
        message=SPACE.sub(" ", message).strip(),
    )


def clinc_label(intent: str, domains: dict[str, list[str]]) -> str | None:
    if intent in {
        "change_volume",
        "sync_device",
        "reset_settings",
        "find_phone",
        "make_call",
        "smart_home",
    }:
        return "ood"
    if intent in {
        "recipe",
        "meal_suggestion",
        "ingredient_substitution",
        "cook_time",
        "restaurant_suggestion",
        "translate",
        "travel_suggestion",
        "carry_on",
        "greeting",
        "tell_joke",
        "fun_fact",
        "thank_you",
        "meaning_of_life",
        "do_you_have_pets",
        "what_are_your_hobbies",
    }:
        return "general_assistance"
    if intent in domains["banking"] + domains["credit_cards"]:
        return "finance"
    return None


def ingest() -> list[Row]:
    candidates: list[Row] = []
    for split in ("train", "test"):
        csv_text = source_bytes(f"banking-{split}.csv").decode("utf-8")
        for i, item in enumerate(csv.DictReader(csv_text.splitlines())):
            candidates.append(
                row(
                    "banking",
                    f"{split}-{i}",
                    "finance",
                    item["text"],
                    item["category"],
                    item["category"],
                )
            )
        for i, raw in enumerate(source_bytes(f"gsm8k-{split}.jsonl").splitlines()):
            candidates.append(
                row(
                    "gsm8k",
                    f"{split}-{i}",
                    "mathematics",
                    json.loads(raw)["question"],
                    "word_problem",
                    f"{split}-{i}",
                )
            )
    for item in json.loads(source_bytes("mbpp-sanitized-mbpp.json")):
        identity = str(item["task_id"])
        candidates.append(row("mbpp", identity, "coding", item["prompt"], "python_task", identity))
    domains = json.loads(source_bytes("clinc-domains.json"))
    for split, items in json.loads(source_bytes("clinc-data_full.json")).items():
        for i, (message, intent) in enumerate(items):
            if (label := clinc_label(intent, domains)) is not None:
                candidates.append(row("clinc", f"{split}-{i}", label, message, intent, intent))
    # Cap each source/outcome and each labeled intent before expensive near-duplicate checks.
    by_source: Counter[tuple[str, str]] = Counter()
    by_intent: Counter[tuple[str, str]] = Counter()
    selected = []
    for candidate in sorted(candidates, key=lambda item: key(item.id)):
        bucket = (candidate.source, candidate.label)
        intent_bucket = (candidate.source, candidate.original_label)
        if by_source[bucket] >= 650 or (
            candidate.source in ("banking", "clinc") and by_intent[intent_bucket] >= 55
        ):
            continue
        selected.append(candidate)
        by_source[bucket] += 1
        by_intent[intent_bucket] += 1
    path = Path("data/classification-v2/train.jsonl")
    for raw in path.read_bytes().splitlines():
        example = Example.model_validate_json(raw)
        selected.append(
            Row(
                id=example.id,
                group=example.group,
                source="synthetic-v2",
                label=example.label.value,
                original_label=example.label.value,
                message=example.message,
                recent_context=example.recent_context,
            )
        )
    selected.extend(Row.model_validate_json(line) for line in REVIEW.read_bytes().splitlines())
    return selected


def fingerprint(item: Row) -> str:
    texts = [*item.recent_context, item.message]
    return "\x1e".join(" ".join(WORD.findall(normalize(text))) or normalize(text) for text in texts)


@dataclass
class Clean:
    groups: list[list[Row]]
    counts: dict[str, int]


def clean(rows: list[Row]) -> Clean:
    if len({item.id for item in rows}) != len(rows):
        raise ValueError("Repeated source ID")
    exact: dict[str, list[Row]] = defaultdict(list)
    for item in rows:
        exact[fingerprint(item)].append(item)
    stats = Counter(input=len(rows))
    kept: list[Row] = []
    aliases: list[set[str]] = []
    for group in exact.values():
        if len({item.label for item in group}) != 1:
            stats["conflicting_exact_removed"] += len(group)
            continue
        stats["exact_removed"] += len(group) - 1
        kept.extend(
            sorted(group, key=lambda item: (item.source != "synthetic-v3", key(item.id)))[:1]
        )
        aliases.append({item.group for item in group})

    parents = list(range(len(kept)))

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def merge(a: int, b: int) -> None:
        parents[root(b)] = root(a)

    original_groups: dict[str, int] = {}
    template_groups: dict[str, int] = {}
    blocks: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    texts = [fingerprint(item) for item in kept]
    conflicting: set[int] = set()
    for i, item in enumerate(kept):
        for alias in sorted(aliases[i]):
            merge(original_groups.setdefault(alias, i), i)
        text = texts[i]
        template = NUMBER.sub("#", text)
        if template != text and len(text) >= 16:
            index = template_groups.setdefault(template, i)
            if index != i:
                if item.label == kept[index].label:
                    merge(index, i)
                    stats["template_links"] += 1
                else:
                    conflicting.update((i, index))
        tokens = text.split()
        shingles = set(zip(tokens, tokens[1:], tokens[2:], strict=False))
        for shingle in shingles:
            blocks[shingle].append(i)

    for a, b in sorted({pair for indices in blocks.values() for pair in combinations(indices, 2)}):
        first, second = texts[a], texts[b]
        if min(len(first), len(second)) < 16:
            continue
        if SequenceMatcher(None, first, second, autojunk=False).ratio() >= 0.90:
            if kept[a].label != kept[b].label:
                conflicting.update((a, b))
            else:
                merge(a, b)
                stats["near_duplicate_links"] += 1
    stats["conflicting_near_removed"] = len(conflicting)
    groups: dict[int, list[Row]] = defaultdict(list)
    for i, item in enumerate(kept):
        if i not in conflicting:
            groups[root(i)].append(item)
    return Clean(list(groups.values()), dict(stats))


def split_groups(groups: list[list[Row]]) -> dict[str, list[Row]]:
    splits: dict[str, list[Row]] = {name: [] for name in RATIOS}
    sizes: dict[str, Counter[tuple[str, str]]] = {name: Counter() for name in RATIOS}
    totals = Counter((r.source, r.label) for group in groups for r in group)
    ordered = sorted(
        groups,
        key=lambda group: (
            not any(r.source == "synthetic-v3" for r in group),
            -len(group),
            key(min(r.id for r in group)),
        ),
    )
    for group in ordered:
        counts = Counter((r.source, r.label) for r in group)
        if any(r.source == "synthetic-v3" for r in group):
            target = "test"
        else:
            target = min(
                RATIOS,
                key=lambda name: sum(
                    (2 * sizes[name][bucket] + count)
                    * count
                    / max(1, totals[bucket] * RATIOS[name])
                    for bucket, count in counts.items()
                ),
            )
        component = min(item.group for item in group)
        splits[target].extend(item.model_copy(update={"group": component}) for item in group)
        sizes[target].update(counts)
    return {name: sorted(items, key=lambda item: key(item.id)) for name, items in splits.items()}


def safe_cell(text: str) -> str:
    return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) else text


def review_csv(rows: list[Row], file: Path) -> None:
    columns = (
        "id",
        "source",
        "message",
        "context",
        "proposed_label",
        "confirmed_label",
        "multiple_domains",
        "ambiguous",
        "out_of_domain",
        "unnatural",
        "notes",
    )
    by_label: dict[str, list[Row]] = defaultdict(list)
    for item in rows:
        by_label[item.label].append(item)
    sample: list[Row] = []
    while len(sample) < 128 and any(by_label.values()):
        for label in OUTCOMES:
            if by_label[label] and len(sample) < 128:
                sample.append(by_label[label].pop(0))
    with file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for item in sample:
            writer.writerow(
                [
                    item.id,
                    item.source,
                    safe_cell(item.message),
                    safe_cell(json.dumps(item.recent_context)),
                    item.label,
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                ]
            )


def build() -> None:
    cleaned = clean(ingest())
    splits = split_groups(cleaned.groups)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {}
    seen: set[str] = set()
    for name, items in splits.items():
        groups = {item.group for item in items}
        if groups & seen or set(item.label for item in items) != set(OUTCOMES):
            raise ValueError(f"Group leakage or missing outcome in {name}")
        seen.update(groups)
        payload = "".join(item.model_dump_json() + "\n" for item in items).encode()
        (OUT / f"{name}.jsonl").write_bytes(payload)
        manifest[name] = {
            "count": len(items),
            "sha256": digest(payload),
            "labels": dict(Counter(item.label for item in items)),
            "sources": dict(Counter(item.source for item in items)),
            "source_by_label": {
                label: dict(Counter(item.source for item in items if item.label == label))
                for label in OUTCOMES
            },
        }
    review_csv(
        sorted(splits["test"], key=lambda item: item.source != "synthetic-v3"), OUT / "review.csv"
    )
    output = {
        "dataset": "classification-v3",
        "seed": SEED,
        "ratios": RATIOS,
        "licenses": LICENSES,
        "cleaning": cleaned.counts,
        "splits": manifest,
        "publisher_sources": SOURCES,
        "local_inputs": {
            str(path.as_posix()): digest(path.read_bytes())
            for path in (Path("data/classification-v2/train.jsonl"), REVIEW)
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "splits": {name: len(items) for name, items in splits.items()},
                "cleaning": cleaned.counts,
            }
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Acquire and build the CX-003B dataset")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download:
        acquire()
    build()


if __name__ == "__main__":
    main()
