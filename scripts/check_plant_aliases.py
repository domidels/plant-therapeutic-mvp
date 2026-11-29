"""Report aliases shared by several plants in ``app/data/seed_plants.csv``.

A shared alias usually means one plant is listed twice under two canonical names
(e.g. "peppermint" and "mint (peppermint)"). Both rows then match the same text,
and the nested-name rule may keep the less readable name. Outputs a Markdown
report (used as the CI job summary). Exits 0: this is a warning, not a gate —
merging rows changes canonical names stored in Turso, so it is a manual decision.

Usage: python scripts/check_plant_aliases.py [path/to/seed_plants.csv]
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

DEFAULT_CSV = Path(__file__).resolve().parent.parent / "app" / "data" / "seed_plants.csv"


def shared_aliases(csv_path: Path) -> dict[str, list[str]]:
    owners: dict[str, set[str]] = defaultdict(set)
    with csv_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            canonical = row["canonical"].strip().lower()
            for alias in [canonical, *(row.get("aliases") or "").split(",")]:
                alias = alias.strip().lower()
                if alias:
                    owners[alias].add(canonical)
    return {a: sorted(c) for a, c in sorted(owners.items()) if len(c) > 1}


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV
    groups: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for alias, canonicals in shared_aliases(path).items():
        groups[tuple(canonicals)].append(alias)

    print("### Plant dataset: possible duplicate entries\n")
    if not groups:
        print("None found.")
        return 0
    print(f"{len(groups)} group(s) of canonical names share aliases:\n")
    print("| Canonical names | Shared aliases |\n|---|---|")
    for canonicals, aliases in sorted(groups.items()):
        print(f"| {' / '.join(canonicals)} | {', '.join(aliases)} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
