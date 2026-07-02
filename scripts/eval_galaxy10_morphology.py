"""Evaluate Galaxy10 morphology generations as 10-way classification.

The script has two modes:
  1. Generate predictions from a VLM checkpoint, then score them.
  2. Score an existing JSONL via ``--predictions``.

Outputs:
  - predictions.jsonl, when generation is run
  - metrics.json
  - confusion_matrix.csv
  - per_sample.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import string
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from corpus.galaxy_zoo import GALAXY10_CLASSES  # noqa: E402
from inference import load_vlm, run_inference  # noqa: E402


DEFAULT_PROMPT = "What is the Galaxy10 morphological classification of this galaxy?"

CLASS_ALIASES: Dict[int, List[str]] = {
    0: ["disturbed galaxies", "disturbed galaxy", "irregular distorted galaxy"],
    1: ["merging galaxies", "merging galaxy", "pair of merging galaxies", "colliding galaxies"],
    2: ["round smooth galaxies", "round smooth galaxy", "round smooth elliptical galaxy"],
    3: [
        "in-between round smooth galaxies",
        "in between round smooth galaxies",
        "in-between round smooth galaxy",
        "intermediate round smooth galaxy",
        "slightly flattened smooth galaxy",
    ],
    4: [
        "cigar shaped smooth galaxies",
        "cigar-shaped smooth galaxies",
        "cigar shaped smooth galaxy",
        "elongated smooth galaxy",
    ],
    5: ["barred spiral galaxies", "barred spiral galaxy", "barred spiral"],
    6: [
        "unbarred tight spiral galaxies",
        "unbarred tight spiral galaxy",
        "tight spiral galaxy",
        "tightly wound spiral galaxy",
    ],
    7: [
        "unbarred loose spiral galaxies",
        "unbarred loose spiral galaxy",
        "loose spiral galaxy",
        "loosely wound spiral galaxy",
    ],
    8: [
        "edge-on galaxies without bulge",
        "edge on galaxies without bulge",
        "edge-on galaxy without bulge",
        "edge on galaxy without bulge",
    ],
    9: [
        "edge-on galaxies with bulge",
        "edge on galaxies with bulge",
        "edge-on galaxy with bulge",
        "edge on galaxy with bulge",
    ],
}

PREDICTION_KEYS = ("prediction", "response", "output", "generated_text")


def normalize(text: str) -> str:
    text = text.lower()
    text = text.replace("edge-on", "edge on").replace("cigar-shaped", "cigar shaped")
    text = text.replace("in-between", "in between")
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = [
        token for token in re.split(r"\s+", text.strip())
        if token and token not in {"a", "an", "the"}
    ]
    return " ".join(tokens)


def class_aliases() -> List[tuple[int, str]]:
    aliases: List[tuple[int, str]] = []
    for label, names in CLASS_ALIASES.items():
        names = [GALAXY10_CLASSES[label], *names]
        aliases.extend((label, normalize(name)) for name in names)
    aliases.sort(key=lambda item: len(item[1]), reverse=True)
    return aliases


ALIASES = class_aliases()


def prediction_to_label(text: str) -> Optional[int]:
    norm = f" {normalize(text)} "
    for label, alias in ALIASES:
        if f" {alias} " in norm:
            return label
    return None


def load_reference_samples(records_json: str) -> List[dict]:
    with open(records_json, "r", encoding="utf-8") as f:
        records = json.load(f)

    by_image: Dict[str, dict] = {}
    for rec in records:
        image = rec.get("image")
        if not image or image in by_image:
            continue
        label = rec.get("label")
        class_name = rec.get("class_name")
        if label is None and class_name in GALAXY10_CLASSES:
            label = GALAXY10_CLASSES.index(class_name)
        if label is None:
            convs = rec.get("conversations") or []
            if len(convs) > 1:
                label = prediction_to_label(convs[1].get("value", ""))
        if label is None:
            continue
        label = int(label)
        by_image[image] = {
            "image": image,
            "label": label,
            "class_name": GALAXY10_CLASSES[label],
        }
    return list(by_image.values())


def get_first(row: dict, keys: Iterable[str]) -> Optional[str]:
    for key in keys:
        if row.get(key) is not None:
            return str(row[key])
    return None


def load_prediction_rows(predictions: str, references: List[dict]) -> List[dict]:
    ref_by_image = {r["image"]: r for r in references}
    rows = []
    with open(predictions, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            pred = get_first(row, PREDICTION_KEYS)
            image = row.get("image")
            ref = ref_by_image.get(image)
            if pred is None or ref is None:
                continue
            rows.append({**ref, "prediction": pred, "source_line": line_no})
    return rows


def generate_predictions(args: argparse.Namespace, references: List[dict]) -> Path:
    out_path = Path(args.output_dir) / "predictions.jsonl"
    model = load_vlm(args.config, args.checkpoint, args.device)
    with out_path.open("w", encoding="utf-8") as f:
        for idx, ref in enumerate(references, 1):
            image_path = str(Path(args.image_dir) / ref["image"])
            prediction = run_inference(
                model=model,
                image_path=image_path,
                prompt=args.prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                device=args.device,
            )
            row = {
                **ref,
                "prompt": args.prompt,
                "prediction": prediction,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{idx}/{len(references)}] {ref['image']}: {prediction[:100]}")
    return out_path


def score_rows(rows: List[dict]) -> tuple[dict, List[dict], List[List[int]]]:
    confusion = [[0 for _ in GALAXY10_CLASSES] for _ in GALAXY10_CLASSES]
    per_sample = []
    unknown = 0
    correct = 0
    support = defaultdict(int)
    class_hits = defaultdict(int)

    for row in rows:
        gold = int(row["label"])
        pred = prediction_to_label(row["prediction"])
        hit = pred == gold
        support[gold] += 1
        if hit:
            correct += 1
            class_hits[gold] += 1
        if pred is None:
            unknown += 1
        else:
            confusion[gold][pred] += 1
        per_sample.append(
            {
                **row,
                "predicted_label": pred,
                "predicted_class": GALAXY10_CLASSES[pred] if pred is not None else None,
                "correct": hit,
            }
        )

    n = len(rows)
    per_class = {
        GALAXY10_CLASSES[i]: round(class_hits[i] / support[i], 4) if support[i] else 0.0
        for i in range(len(GALAXY10_CLASSES))
    }
    supported_scores = [
        class_hits[i] / support[i]
        for i in range(len(GALAXY10_CLASSES))
        if support[i]
    ]
    metrics = {
        "n": n,
        "accuracy": round(correct / n, 4) if n else 0.0,
        "macro_accuracy": round(sum(supported_scores) / len(supported_scores), 4)
        if supported_scores else 0.0,
        "macro_accuracy_all_classes": round(
            sum(per_class.values()) / len(GALAXY10_CLASSES),
            4,
        ),
        "unknown": unknown,
        "unknown_rate": round(unknown / n, 4) if n else 0.0,
        "per_class_accuracy": per_class,
        "classes": GALAXY10_CLASSES,
    }
    return metrics, per_sample, confusion


def write_outputs(
    output_dir: str,
    metrics: dict,
    per_sample: List[dict],
    confusion: List[List[int]],
) -> None:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    with (out_dir / "per_sample.jsonl").open("w", encoding="utf-8") as f:
        for row in per_sample:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with (out_dir / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["gold\\pred", *GALAXY10_CLASSES])
        for class_name, row in zip(GALAXY10_CLASSES, confusion):
            writer.writerow([class_name, *row])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Galaxy10 morphology accuracy.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--image-dir", default=None)
    parser.add_argument("--records-json", required=True)
    parser.add_argument("--output-dir", default="galaxy10_eval")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--predictions", default=None)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    references = load_reference_samples(args.records_json)
    if not references:
        raise SystemExit(f"No labeled samples found in {args.records_json}")

    predictions = args.predictions
    if predictions is None:
        missing = [
            name for name in ("config", "checkpoint", "image_dir")
            if getattr(args, name.replace("-", "_"), None) is None
        ]
        if missing:
            raise SystemExit(
                "Generation mode requires --config, --checkpoint, and --image-dir "
                "(or pass --predictions for offline scoring)."
            )
        predictions = str(generate_predictions(args, references))

    rows = load_prediction_rows(predictions, references)
    if not rows:
        raise SystemExit(f"No scorable prediction rows found in {predictions}")

    metrics, per_sample, confusion = score_rows(rows)
    write_outputs(args.output_dir, metrics, per_sample, confusion)
    print(json.dumps(metrics, indent=2))
    print(f"\nWrote metrics, per-sample rows, and confusion matrix to {args.output_dir}")


if __name__ == "__main__":
    main()
