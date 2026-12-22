#!/usr/bin/env python3
"""Read-only comparison of UNSW-NB15 split labels and aggregate event statistics.

Run from the repository root:
    .\.venv\Scripts\python.exe src\analyze_dataset.py
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TRAIN = DATA / "UNSW_NB15_training-set.csv"
TEST = DATA / "UNSW_NB15_testing-set.csv"
EVENTS = DATA / "UNSW-NB15_LIST_EVENTS.csv"


def canonical_category(value: str) -> str:
    value = value.strip()
    aliases = {
        "normal": "Normal", "backdoors": "Backdoor", "backdoor": "Backdoor",
        "dos": "DoS", "fuzzers": "Fuzzers", "exploits": "Exploits",
        "generic": "Generic", "reconnaissance": "Reconnaissance",
        "analysis": "Analysis", "shellcode": "Shellcode", "worms": "Worms",
    }
    return aliases.get(value.casefold(), value.strip())


def read_split(path: Path) -> tuple[int, Counter[str]]:
    counts: Counter[str] = Counter()
    rows = 0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"attack_cat", "label"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path.name}: missing required columns {sorted(required)}")
        for row in reader:
            rows += 1
            counts[canonical_category(row["attack_cat"])] += 1
    return rows, counts


def read_events(path: Path) -> tuple[int, Counter[str], Counter[tuple[str, str]]]:
    category_counts: Counter[str] = Counter()
    subcategory_counts: Counter[tuple[str, str]] = Counter()
    total = 0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"Attack category", "Attack subcategory", "Number of events"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path.name}: missing required columns {sorted(required)}")
        for row in reader:
            raw_category = (row["Attack category"] or "").strip()
            raw_subcategory = (row["Attack subcategory"] or "").strip()
            raw_count = (row["Number of events"] or "").strip()
            if raw_category.casefold() == "total" or raw_count.casefold() == "total":
                continue
            if not raw_category or not raw_count:
                continue
            category = canonical_category(raw_category)
            count = int(raw_count.replace(",", ""))
            category_counts[category] += count
            subcategory_counts[(category, raw_subcategory or "(blank)")] += count
            total += count
    return total, category_counts, subcategory_counts


def print_counts(title: str, counts: Counter[str], total: int) -> None:
    print(f"\n{title} (total={total:,})")
    print("-" * 58)
    for category, count in counts.most_common():
        pct = count / total * 100 if total else 0
        print(f"{category:<20} {count:>12,}  ({pct:6.2f}%)")


def main() -> None:
    for path in (TRAIN, TEST, EVENTS):
        if not path.is_file():
            raise FileNotFoundError(f"Required dataset file not found: {path}")

    train_rows, train_counts = read_split(TRAIN)
    test_rows, test_counts = read_split(TEST)
    event_total, event_counts, subcategory_counts = read_events(EVENTS)

    print("NETGUARD AI | UNSW-NB15 CATEGORY AUDIT")
    print("READ-ONLY: source CSV files are not modified.")
    print_counts("TRAINING attack_cat", train_counts, train_rows)
    print_counts("TESTING attack_cat", test_counts, test_rows)
    print_counts("LIST_EVENTS aggregate counts", event_counts, event_total)

    split_categories = set(train_counts) | set(test_counts)
    event_categories = set(event_counts)
    print("\nCATEGORY COVERAGE")
    print("-" * 58)
    print("Categories in train/test:", ", ".join(sorted(split_categories)))
    print("Categories in LIST_EVENTS:", ", ".join(sorted(event_categories)))
    print("Only in train/test:", sorted(split_categories - event_categories))
    print("Only in LIST_EVENTS:", sorted(event_categories - split_categories))

    print("\nNORMALIZED EVENT SUBCATEGORIES")
    print("-" * 58)
    ordered = sorted(
        subcategory_counts.items(),
        key=lambda item: (item[0][0], -item[1], item[0][1].casefold()),
    )
    for (category, subcategory), count in ordered:
        print(f"{category:<18} | {subcategory:<42} | {count:>10,}")

    print("\nINTERPRETATION")
    print("- LIST_EVENTS is aggregate event-count data, not per-flow training rows.")
    print("- Its total must not be expected to equal train/test row counts.")
    print("- Category aliases are normalized in memory only; source files remain unchanged.")
    print("- Use train/test attack_cat as the supervised target label source.")


if __name__ == "__main__":
    main()
