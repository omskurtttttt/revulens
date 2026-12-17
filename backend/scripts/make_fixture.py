"""Generate a small deterministic synthetic dataset fixture for code-path testing.

This fixture is strictly synthetic and exists only to verify training, evaluation,
splitting, gating, and retraining code paths. Never report metrics from it as thesis results.
"""

import argparse
import csv
import random
from pathlib import Path

from backend.app.data.schema import (
    LABEL_COMPUTER_GENERATED,
    LABEL_GENUINE,
    MERGED_COLUMNS,
    DatasetLanguage,
    DatasetRecord,
)

DEFAULT_OUTPUT_PATH = Path("backend/tests/fixtures/synthetic_reviews.csv")

_CATEGORIES = ("Gadgets", "Beauty", "Fashion", "Home", "Food", "Baby")
_LOCAL_PLATFORMS = ("shopee", "lazada", "tiktok")

_FILIPINO_GENUINE_TEMPLATES = (
    "Maayos ang pagkakabalot ng {cat} item na ito at mabilis dumating sa amin.",
    "Sulit naman ang bayad ko sa {cat} product na ito, gumagana nang maayos.",
    "Sakto lang ang kalidad para sa presyo, salamat po sa mabait na seller.",
    "Medyo matagal dumating pero maayos naman ang kondisyon ng gamit pagbukas.",
    "Nagustuhan ng pamilya ko ang {cat} order namin, maayos ang tahi at balot.",
)

_FILIPINO_CG_TEMPLATES = (
    "Ang {cat} produktong ito ay nagbibigay ng kahanga-hangang kalidad at perpektong karanasan.",
    "Lubos kong inirerekomenda ang {cat} item na ito dahil sa pambihirang tibay at disenyo.",
    "Napakahusay ng pagkakagawa at walang kapantay ang serbisyo mula simula hanggang dulo.",
    "Isang pambihirang {cat} produkto na lumampas sa lahat ng aking inaasahan sa paggamit.",
    "Walang kapintasan ang bawat detalye ng produktong ito at tunay na sulit bilhin.",
)

_TAGLISH_GENUINE_TEMPLATES = (
    "Okay naman yung {cat} item, fast delivery din and maayos ang packaging pagdating.",
    "Legit yung quality ng {cat} order ko, medyo maliit lang pero sulit na rin.",
    "Nice siya gamitin araw-araw, mabilis kausap si seller and complete naman dumating.",
    "Maganda yung finish ng product kaso may konting yupi sa box, okay pa rin.",
    "Super helpful sa bahay nitong {cat} item, hindi sayang pera ko dito.",
)

_TAGLISH_CG_TEMPLATES = (
    "This {cat} product ay talagang exceptional at nag-exceed ng expectations ko sa quality.",
    "Sobrang seamless ng experience with this {cat} item, highly recommended sa lahat.",
    "Flawless ang craftsmanship ng product na ito and remarkable ang performance every day.",
    "Outstanding ang features ng {cat} item na ito, isang must-have para sa bawat buyer.",
    "Tunay na impressive ang durability and design, definitely worth every peso spent.",
)

_ENGLISH_GENUINE_TEMPLATES = (
    "Works fine for daily use in {cat}, arrived on time with standard packaging.",
    "Decent quality for the price, though the instructions could be clearer.",
    "Used this {cat} item for two weeks now and it does what it says.",
    "Good value overall, minor scuff on the box but the item itself is fine.",
)

_ENGLISH_CG_TEMPLATES = (
    "This {cat} product exceeded all expectations with flawless craftsmanship and performance.",
    "An extraordinary {cat} addition offering seamless reliability and remarkable everyday value.",
    "Highly recommended for anyone seeking outstanding quality and exceptional durability.",
    "Impressive attention to detail makes this {cat} item an unmatched choice in its class.",
)


def build_synthetic_records(
    local_pairs_per_language: int = 45,
    english_per_class: int = 30,
    seed: int = 42,
) -> list[DatasetRecord]:
    """Build deterministic, shuffled synthetic DatasetRecord rows across all schema paths."""
    rng = random.Random(seed)
    records: list[DatasetRecord] = []

    product_counter = 1
    local_groups: tuple[tuple[DatasetLanguage, tuple[str, ...], tuple[str, ...]], ...] = (
        ("Filipino", _FILIPINO_GENUINE_TEMPLATES, _FILIPINO_CG_TEMPLATES),
        ("Taglish", _TAGLISH_GENUINE_TEMPLATES, _TAGLISH_CG_TEMPLATES),
    )
    for lang, gen_templates, cg_templates in local_groups:
        for idx in range(local_pairs_per_language):
            category = _CATEGORIES[idx % len(_CATEGORIES)]
            platform = _LOCAL_PLATFORMS[idx % len(_LOCAL_PLATFORMS)]
            rating = (idx % 5) + 1
            product_id = f"SYN-P{product_counter:03d}"
            product_counter += 1

            gen_text = gen_templates[idx % len(gen_templates)].format(cat=category.lower())
            cg_text = cg_templates[idx % len(cg_templates)].format(cat=category.lower())

            records.append(
                DatasetRecord(
                    text=f"{gen_text} (ref {product_id})",
                    rating=rating,
                    category=category,
                    platform=platform,
                    language=lang,
                    product_id=product_id,
                    label=LABEL_GENUINE,
                    source="collected",
                    batch_id=None,
                )
            )
            records.append(
                DatasetRecord(
                    text=f"{cg_text} (ref {product_id})",
                    rating=rating,
                    category=category,
                    platform=platform,
                    language=lang,
                    product_id=product_id,
                    label=LABEL_COMPUTER_GENERATED,
                    source="generated",
                    batch_id="synthetic-batch-001",
                )
            )

    for idx in range(english_per_class):
        category = _CATEGORIES[idx % len(_CATEGORIES)]
        rating = (idx % 5) + 1
        pid_gen = f"AMZ-OR-{idx + 1:03d}"
        pid_cg = f"AMZ-CG-{idx + 1:03d}"

        en_gen_tpl = _ENGLISH_GENUINE_TEMPLATES[idx % len(_ENGLISH_GENUINE_TEMPLATES)]
        en_cg_tpl = _ENGLISH_CG_TEMPLATES[idx % len(_ENGLISH_CG_TEMPLATES)]

        records.append(
            DatasetRecord(
                text=f"{en_gen_tpl.format(cat=category.lower())} [{pid_gen}]",
                rating=rating,
                category=category,
                platform="amazon",
                language="en",
                product_id=pid_gen,
                label=LABEL_GENUINE,
                source="benchmark",
                batch_id=None,
            )
        )
        records.append(
            DatasetRecord(
                text=f"{en_cg_tpl.format(cat=category.lower())} [{pid_cg}]",
                rating=rating,
                category=category,
                platform="amazon",
                language="en",
                product_id=pid_cg,
                label=LABEL_COMPUTER_GENERATED,
                source="benchmark",
                batch_id=None,
            )
        )

    rng.shuffle(records)
    return records


def write_fixture_csv(records: list[DatasetRecord], output_path: Path) -> Path:
    """Write DatasetRecord rows to UTF-8 CSV using MERGED_COLUMNS order."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(MERGED_COLUMNS))
        writer.writeheader()
        for rec in records:
            row = rec.model_dump()
            if row["batch_id"] is None:
                row["batch_id"] = ""
            writer.writerow(row)
    return output_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for synthetic fixture generation."""
    parser = argparse.ArgumentParser(
        description="Generate synthetic RevuLens dataset fixture for code-path testing."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Destination CSV path for the synthetic fixture.",
    )
    parser.add_argument(
        "--local-pairs",
        type=int,
        default=45,
        help="Number of collected+generated pairs per local language (Filipino, Taglish).",
    )
    parser.add_argument(
        "--english-per-class",
        type=int,
        default=30,
        help="Number of English benchmark rows per class.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for shuffling.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint to generate and write the synthetic dataset fixture."""
    args = parse_args(argv)
    records = build_synthetic_records(
        local_pairs_per_language=args.local_pairs,
        english_per_class=args.english_per_class,
        seed=args.seed,
    )
    out = write_fixture_csv(records, args.output)
    print(f"[SYNTHETIC FIXTURE] Wrote {len(records)} synthetic rows to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
