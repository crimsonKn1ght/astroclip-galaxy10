"""Build Galaxy10 DECaLS LLaVA-format train/test data.

Galaxy10 DECaLS (``matthieulel/galaxy10_decals``) provides RGB PNG galaxy cutouts and
10-way morphology labels. This exporter preserves the official HF train/test split,
materializes the images once, and writes records that the repo's existing
``LLaVAPretrainDataset`` can train on.

The first implementation path is ``--image-mode png_rgb``. ``native_grz`` is reserved for
future Legacy Survey flux cutouts; the preprocessing implementation exists, but this HF
dataset does not carry native g/r/z flux planes.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import os
import sys
from pathlib import Path
from typing import Iterable, List

from datasets import load_dataset
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from corpus.galaxy_zoo import GALAXY10_CLASSES, GALAXY10_DESCRIPTIONS

IMAGE_TOKEN = "<image>"

GALAXY10_SINGULAR = {
    "Disturbed Galaxies": "a disturbed galaxy",
    "Merging Galaxies": "a pair of merging galaxies",
    "Round Smooth Galaxies": "a round, smooth elliptical galaxy",
    "In-between Round Smooth Galaxies": "an in-between round smooth galaxy",
    "Cigar Shaped Smooth Galaxies": "a cigar-shaped smooth galaxy",
    "Barred Spiral Galaxies": "a barred spiral galaxy",
    "Unbarred Tight Spiral Galaxies": "an unbarred tight spiral galaxy",
    "Unbarred Loose Spiral Galaxies": "an unbarred loose spiral galaxy",
    "Edge-on Galaxies without Bulge": "an edge-on galaxy without a bulge",
    "Edge-on Galaxies with Bulge": "an edge-on galaxy with a bulge",
}

CAPTION_PROMPTS = [
    "Describe this galaxy.",
    "Provide a short description of the galaxy in this image.",
    "What does this astronomical image show?",
    "Describe the morphology of the galaxy in the image.",
]

CLASSIFY_PROMPTS = [
    "What type of galaxy is shown in this image?",
    "Classify the morphology of this galaxy.",
    "Which Galaxy10 morphology class does this image belong to?",
]

OPEN_QA_PROMPTS = [
    "What is the morphological classification of this galaxy?",
    "Name the Galaxy10 morphology class for this image.",
]


def record(
    *,
    record_id: str,
    image_name: str,
    label: int,
    prompt: str,
    answer: str,
    record_type: str,
    image_mode: str,
) -> dict:
    class_name = GALAXY10_CLASSES[label]
    return {
        "id": record_id,
        "image": image_name,
        "label": label,
        "class_name": class_name,
        "record_type": record_type,
        "image_mode": image_mode,
        "conversations": [
            {"from": "human", "value": f"{IMAGE_TOKEN}\n{prompt}"},
            {"from": "gpt", "value": answer},
        ],
    }


def alignment_answer(label: int, classify: bool) -> str:
    class_name = GALAXY10_CLASSES[label]
    desc = GALAXY10_DESCRIPTIONS[class_name]
    if classify:
        return f"This image shows {GALAXY10_SINGULAR[class_name]}. {desc}"
    return desc


def build_records_for_image(
    *,
    pair_id: str,
    image_name: str,
    label: int,
    rng: random.Random,
    records_per_image: int,
    include_qa: bool,
    image_mode: str,
    index: int,
) -> List[dict]:
    records: List[dict] = []
    class_name = GALAXY10_CLASSES[label]

    for n in range(records_per_image):
        classify = n % 2 == 1
        prompt = rng.choice(CLASSIFY_PROMPTS if classify else CAPTION_PROMPTS)
        records.append(
            record(
                record_id=f"{pair_id}_align{n}",
                image_name=image_name,
                label=label,
                prompt=prompt,
                answer=alignment_answer(label, classify),
                record_type="alignment_classify" if classify else "alignment_caption",
                image_mode=image_mode,
            )
        )

    if include_qa:
        records.append(
            record(
                record_id=f"{pair_id}_qa_open",
                image_name=image_name,
                label=label,
                prompt=rng.choice(OPEN_QA_PROMPTS),
                answer=class_name,
                record_type="qa_open",
                image_mode=image_mode,
            )
        )

        yes_question = index % 2 == 0
        candidate_label = label if yes_question else (label + 5) % len(GALAXY10_CLASSES)
        records.append(
            record(
                record_id=f"{pair_id}_qa_closed",
                image_name=image_name,
                label=label,
                prompt=(
                    "Is this galaxy best classified as "
                    f"{GALAXY10_CLASSES[candidate_label].lower()}?"
                ),
                answer="yes" if yes_question else "no",
                record_type="qa_closed",
                image_mode=image_mode,
            )
        )

    return records


def iter_rows(args: argparse.Namespace, split: str) -> Iterable[dict]:
    ds = load_dataset(args.hf_id, split=split, streaming=not args.no_streaming)
    rows = iter(ds)
    if args.max_samples is not None:
        rows = itertools.islice(rows, args.max_samples)
    return rows


def export_split(args: argparse.Namespace, split: str, output_name: str) -> tuple[int, int]:
    rng = random.Random(f"{args.seed}-{split}")
    output_dir = Path(args.output_dir).resolve()
    image_dir = output_dir / "images"
    json_path = output_dir / output_name

    if json_path.exists() and not args.overwrite:
        raise SystemExit(f"{json_path} already exists. Pass --overwrite to rebuild it.")

    image_dir.mkdir(parents=True, exist_ok=True)
    rows = iter_rows(args, split)

    records: List[dict] = []
    skipped = 0
    for idx, row in enumerate(tqdm(rows, total=args.max_samples, desc=f"Exporting {split}")):
        try:
            label = int(row["label"])
            pair_id = f"galaxy_{split}_{idx}"
            image_name = f"{pair_id}.png"
            image_path = image_dir / image_name
            if not image_path.exists():
                row["image"].convert("RGB").save(image_path)

            records.extend(
                build_records_for_image(
                    pair_id=pair_id,
                    image_name=image_name,
                    label=label,
                    rng=rng,
                    records_per_image=args.records_per_image,
                    include_qa=args.include_qa,
                    image_mode=args.image_mode,
                    index=idx,
                )
            )
        except Exception as exc:  # keep a long export alive on occasional corrupt rows
            skipped += 1
            print(f"Skipping {split} row {idx}: {exc}")

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"{split}: {len(records)} records, {skipped} skipped -> {json_path}")
    return len(records), skipped


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export Galaxy10 DECaLS train/test splits as LLaVA-format VLM data."
    )
    parser.add_argument("--output-dir", default="datasets/galaxy10_llava")
    parser.add_argument("--hf-id", default="matthieulel/galaxy10_decals")
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--test-split", default="test")
    parser.add_argument("--include-qa", action="store_true")
    parser.add_argument("--records-per-image", type=int, default=2)
    parser.add_argument(
        "--image-mode",
        choices=["png_rgb", "native_grz"],
        default="png_rgb",
        help="native_grz is for future native Legacy Survey flux cutouts, not the HF PNG set.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--no-streaming", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.records_per_image < 1:
        raise SystemExit("--records-per-image must be >= 1")
    if args.image_mode == "native_grz":
        raise SystemExit(
            "matthieulel/galaxy10_decals ships display PNGs, not native g/r/z fluxes. "
            "Use --image-mode png_rgb for this builder."
        )

    print(
        f"Exporting {args.hf_id}: train={args.train_split}, test={args.test_split}, "
        f"cap={args.max_samples}, include_qa={args.include_qa}"
    )
    train_count, train_skipped = export_split(args, args.train_split, "train.json")
    test_count, test_skipped = export_split(args, args.test_split, "test.json")
    print("\nExport complete")
    print(f"Train records: {train_count} ({train_skipped} skipped)")
    print(f"Test records:  {test_count} ({test_skipped} skipped)")
    print(f"Images: {Path(args.output_dir).resolve() / 'images'}")


if __name__ == "__main__":
    main()
