import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data.image_processing import AstroCLIPImageProcessor, decals_to_rgb
from training.checkpoint import resolve_checkpoint_dir
from vlm_model.vision_encoder import BACKBONE_FORWARD_MODES, AstroCLIPVisionEncoder
from scripts.build_galaxy_trainset import build_records_for_image
from scripts.eval_galaxy10_morphology import (
    GALAXY10_CLASSES,
    prediction_to_label,
    score_rows,
)


class AstroCLIPImageProcessorTest(unittest.TestCase):
    def test_png_rgb_processor_outputs_144_tensor(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "galaxy.png"
            image = Image.fromarray(np.full((256, 256, 3), 128, dtype=np.uint8))
            image.save(path)

            processor = AstroCLIPImageProcessor(image_size=144, image_mode="png_rgb")
            tensor = processor.process_path(str(path))

        self.assertEqual(tuple(tensor.shape), (3, 144, 144))
        self.assertGreaterEqual(float(tensor.min()), 0.0)
        self.assertLessEqual(float(tensor.max()), 1.0)

    def test_decals_to_rgb_outputs_unit_rgb(self):
        image = np.ones((3, 152, 152), dtype=np.float32)
        rgb = decals_to_rgb(torch.from_numpy(image))
        self.assertEqual(tuple(rgb.shape), (3, 152, 152))
        self.assertGreaterEqual(float(rgb.min()), 0.0)
        self.assertLessEqual(float(rgb.max()), 1.0)


class AstroCLIPBackboneForwardTest(unittest.TestCase):
    """Argument validation runs before the optional AstroCLIP import, so these need no weights."""

    def test_default_mode_keeps_positional_embeddings(self):
        self.assertEqual(BACKBONE_FORWARD_MODES[0], "dinov2")

    def test_unknown_backbone_forward_is_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            AstroCLIPVisionEncoder(backbone_forward="no_such_mode")
        self.assertIn("backbone_forward", str(ctx.exception))

    def test_unknown_feature_is_rejected(self):
        with self.assertRaises(ValueError):
            AstroCLIPVisionEncoder(feature="pooled")


class Galaxy10RecordBuilderTest(unittest.TestCase):
    def test_records_include_alignment_and_balanced_qa(self):
        import random

        records = build_records_for_image(
            pair_id="galaxy_train_0",
            image_name="galaxy_train_0.png",
            label=5,
            rng=random.Random(42),
            records_per_image=2,
            include_qa=True,
            image_mode="png_rgb",
            index=1,
        )
        self.assertEqual(len(records), 4)
        self.assertEqual(records[0]["class_name"], GALAXY10_CLASSES[5])
        self.assertEqual(records[-1]["record_type"], "qa_closed")
        self.assertEqual(records[-1]["conversations"][1]["value"], "no")
        json.dumps(records)


class ResolveCheckpointDirTest(unittest.TestCase):
    @staticmethod
    def _make(root: Path, *names: str) -> None:
        for name in names:
            (root / name).mkdir(parents=True, exist_ok=True)
            (root / name / "connector.safetensors").touch()

    def test_checkpoint_dir_is_used_as_is(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make(root, "checkpoint-200")
            target = str(root / "checkpoint-200")
            self.assertEqual(resolve_checkpoint_dir(target), target)

    def test_run_dir_resolves_to_highest_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Lexicographic ordering would wrongly pick checkpoint-800.
            self._make(root, "checkpoint-200", "checkpoint-800", "checkpoint-1497")
            self.assertEqual(
                resolve_checkpoint_dir(str(root)), str(root / "checkpoint-1497")
            )

    def test_checkpoint_without_connector_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make(root, "checkpoint-100")
            (root / "checkpoint-999").mkdir()  # crashed mid-save, no connector
            self.assertEqual(
                resolve_checkpoint_dir(str(root)), str(root / "checkpoint-100")
            )

    def test_empty_run_dir_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                resolve_checkpoint_dir(tmp)

    def test_missing_path_raises(self):
        with self.assertRaises(FileNotFoundError):
            resolve_checkpoint_dir("/nonexistent/stage1/run")


class Galaxy10EvalTest(unittest.TestCase):
    def test_alias_mapper_handles_specific_classes(self):
        self.assertEqual(
            prediction_to_label("This is an unbarred loose spiral galaxy."),
            7,
        )
        self.assertEqual(
            prediction_to_label("The image shows an edge-on galaxy with a bulge."),
            9,
        )
        self.assertEqual(prediction_to_label("A barred spiral is visible."), 5)

    def test_score_rows_confusion_is_10_by_10(self):
        rows = [
            {
                "image": "a.png",
                "label": 5,
                "class_name": GALAXY10_CLASSES[5],
                "prediction": "barred spiral galaxy",
            },
            {
                "image": "b.png",
                "label": 7,
                "class_name": GALAXY10_CLASSES[7],
                "prediction": "round smooth galaxy",
            },
        ]
        metrics, per_sample, confusion = score_rows(rows)
        self.assertEqual(metrics["n"], 2)
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(len(confusion), 10)
        self.assertTrue(all(len(row) == 10 for row in confusion))
        self.assertEqual(len(per_sample), 2)


if __name__ == "__main__":
    unittest.main()
