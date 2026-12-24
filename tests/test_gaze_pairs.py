from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image

from tests._support import ROOT, dark_centroid, make_eye_patch

from tools.gaze_train import KINDS, GazeTrainError, load_config
from tools.gaze_train import pairs, regions
from eye_contact.contracts import Frame
from eye_contact.detector import Box, Detection, EyeDetection, canonical_eye_centers


def _save_rgb(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path, format="PNG")


def _subject_pattern(index: int, size: int = 64) -> np.ndarray:
    pattern = np.empty((size, size, 3), dtype=np.uint8)
    for y in range(size):
        for x in range(size):
            pattern[y, x] = (
                (index * 37 + x * 3) % 256,
                (index * 53 + y * 5) % 256,
                (index * 71 + x + y) % 256,
            )
    return pattern


def _write_local_case(
    base: Path,
    *,
    subjects: int = 4,
    rights_modifier=None,
    record_modifier=None,
    shared_digest: bool = False,
) -> tuple[list[dict], dict, Path, Path]:
    raw = base / "raw"
    rights = {"schema": "gaze-rights-v1", "rights": {}}
    records: list[dict] = []
    shared_negative = _subject_pattern(99)
    for index in range(subjects):
        subject_id = f"human-{index:02d}"
        rights_id = f"rights-{index:02d}"
        rights["rights"][rights_id] = {
            "subject_id": subject_id,
            "status": "granted",
            "allowed_use": ["train", "eval"],
        }
        negative = shared_negative if shared_digest else _subject_pattern(index)
        positive = negative.copy()
        positive[0, 0] = (positive[0, 0].astype(int) + 5) % 256
        src_pos = f"raw/{subject_id}_pos_src.png"
        tgt_pos = f"raw/{subject_id}_pos_tgt.png"
        neg_file = f"raw/{subject_id}_neg.png"
        _save_rgb(base / src_pos, positive)
        _save_rgb(base / tgt_pos, negative)
        _save_rgb(base / neg_file, negative)
        records.append(
            {
                "pair_id": f"pair-{subject_id}-pos",
                "subject_id": subject_id,
                "session_id": f"{subject_id}-s0",
                "source": src_pos,
                "target": tgt_pos,
                "kind": "small_left",
                "edit": 1,
                "origin": "human",
                "rights_id": rights_id,
            }
        )
        records.append(
            {
                "pair_id": f"pair-{subject_id}-neg",
                "subject_id": subject_id,
                "session_id": f"{subject_id}-s0",
                "source": neg_file,
                "target": neg_file,
                "kind": "front",
                "edit": 0,
                "origin": "human",
                "rights_id": rights_id,
            }
        )
    if rights_modifier is not None:
        rights_modifier(rights)
    if record_modifier is not None:
        record_modifier(base, records, rights)
    input_path = base / "input.jsonl"
    input_path.write_text(
        "\n".join(json.dumps(item, sort_keys=True) for item in records) + "\n",
        encoding="utf-8",
    )
    rights_path = base / "rights.json"
    rights_path.write_text(
        json.dumps(rights, ensure_ascii=False), encoding="utf-8"
    )
    return records, rights, input_path, rights_path


class SyntheticPrepareTests(unittest.TestCase):
    def test_default_manifest_counts_and_pixel_reproducibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            out_a = base / "a"
            out_b = base / "b"
            summary_a = pairs.prepare_synthetic(out_a, subjects=10, seed=17)
            summary_b = pairs.prepare_synthetic(out_b, subjects=10, seed=17)
            self.assertEqual(summary_a["pairs"], 60)
            self.assertEqual(summary_a["subjects"], 10)
            self.assertEqual(summary_a["split_subjects"], {"train": 8, "val": 1, "test": 1})
            self.assertEqual(summary_a["split_pairs"], {"train": 48, "val": 6, "test": 6})
            self.assertEqual(summary_a["kind_counts"], {kind: 10 for kind in KINDS})
            self.assertEqual(summary_a["edit_counts"], {"0": 30, "1": 30})
            self.assertEqual(summary_a, summary_b)
            manifest_a = (out_a / "pairs.jsonl").read_text(encoding="utf-8")
            manifest_b = (out_b / "pairs.jsonl").read_text(encoding="utf-8")
            self.assertEqual(manifest_a, manifest_b)
            records = [
                json.loads(line) for line in manifest_a.splitlines() if line.strip()
            ]
            self.assertEqual(len(records), 60)
            self.assertEqual(
                sorted(record["pair_id"] for record in records),
                sorted(record["pair_id"] for record in records),
            )
            subject_split = {}
            digest_split = {}
            for record in records:
                self.assertEqual(set(record), pairs.MANIFEST_KEYS)
                self.assertEqual(record["schema"], "gaze-pair-v1")
                self.assertEqual(record["origin"], "synthetic")
                self.assertEqual(record["rights_status"], "granted")
                self.assertEqual(record["edit"], KINDS[record["kind"]])
                subject_split.setdefault(record["subject_id"], record["split"])
                self.assertEqual(subject_split[record["subject_id"]], record["split"])
                for field in ("source_sha256", "target_sha256"):
                    digest = record[field]
                    owner = digest_split.setdefault(digest, record["split"])
                    self.assertEqual(owner, record["split"])
                source_a = pairs.load_rgb(out_a / record["source"], "source")
                target_a = pairs.load_rgb(out_a / record["target"], "target")
                source_b = pairs.load_rgb(out_b / record["source"], "source")
                target_b = pairs.load_rgb(out_b / record["target"], "target")
                self.assertTrue(np.array_equal(source_a, source_b))
                self.assertTrue(np.array_equal(target_a, target_b))
                self.assertEqual(pairs.image_size(source_a), record["source_size"])
                self.assertEqual(pairs.pixel_digest(source_a), record["source_sha256"])
                self.assertEqual(pairs.pixel_digest(target_a), record["target_sha256"])
                if record["edit"] == 0:
                    self.assertTrue(np.array_equal(source_a, target_a))
                else:
                    self.assertFalse(np.array_equal(source_a, target_a))
                self.assertEqual(len(record["eye_boxes"]), 2)
                self.assertEqual(len(record["target_iris_xy"]), 2)
                if record["kind"] == "closed":
                    self.assertEqual(record["target_iris_xy"], [None, None])

    def test_prepare_rejects_existing_out_tracked_path_and_bad_knobs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            existing = base / "existing"
            existing.mkdir()
            with self.assertRaises(GazeTrainError):
                pairs.prepare_synthetic(existing, subjects=3, seed=17)
            tracked = ROOT / "should-not-be-created-by-gaze-train"
            self.assertFalse(tracked.exists())
            with self.assertRaises(GazeTrainError):
                pairs.prepare_synthetic(tracked, subjects=3, seed=17)
            self.assertFalse(tracked.exists())
            with self.assertRaises(GazeTrainError):
                pairs.prepare_synthetic(base / "small", subjects=2, seed=17)
            self.assertFalse((base / "small").exists())
            with self.assertRaises(GazeTrainError):
                pairs.prepare_synthetic(base / "neg", subjects=3, seed=-1)
            self.assertFalse((base / "neg").exists())


class LocalImportTests(unittest.TestCase):
    def test_valid_import_copies_images_and_records_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            _records, _rights, input_path, rights_path = _write_local_case(base)
            out = base / "out"
            summary = pairs.prepare_local(input_path, rights_path, out, seed=17)
            self.assertEqual(summary["mode"], "local")
            self.assertEqual(summary["pairs"], 8)
            self.assertEqual(summary["origin_counts"], {"human": 2 * 4})
            loaded = [json.loads(line) for line in (out / "pairs.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(loaded), 8)
            for record in loaded:
                self.assertEqual(record["origin"], "human")
                self.assertEqual(record["allowed_use"], ["eval", "train"])
                self.assertEqual(record["rights_status"], "granted")
                self.assertIsNone(record["eye_boxes"])
                self.assertIsNone(record["target_iris_xy"])
                self.assertTrue(record["source"].startswith("images/"))
                source = pairs.load_rgb(out / record["source"], "source")
                target = pairs.load_rgb(out / record["target"], "target")
                self.assertEqual(pairs.pixel_digest(source), record["source_sha256"])
                self.assertEqual(pairs.pixel_digest(target), record["target_sha256"])
                if record["edit"] == 0:
                    self.assertTrue(np.array_equal(source, target))
                else:
                    self.assertFalse(np.array_equal(source, target))

    def test_eval_only_rights_cannot_enter_training_splits(self) -> None:
        split_map = pairs.assign_splits(
            [f"human-{index:02d}" for index in range(4)], 17
        )
        test_subject = next(
            subject for subject, split in split_map.items() if split == "test"
        )

        def modifier(rights):
            for entry in rights["rights"].values():
                if entry["subject_id"] == test_subject:
                    entry["allowed_use"] = ["eval"]

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            _r, _rt, input_path, rights_path = _write_local_case(
                base, rights_modifier=modifier
            )
            summary = pairs.prepare_local(input_path, rights_path, base / "ok", seed=17)
            self.assertEqual(summary["split_pairs"]["test"], 2)
            test_records = [
                json.loads(line)
                for line in (base / "ok" / "pairs.jsonl").read_text(encoding="utf-8").splitlines()
                if json.loads(line)["split"] == "test"
            ]
            self.assertTrue(all(r["subject_id"] == test_subject for r in test_records))
            self.assertTrue(all(r["allowed_use"] == ["eval"] for r in test_records))

        def all_eval_only(rights):
            for entry in rights["rights"].values():
                entry["allowed_use"] = ["eval"]

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            _r, _rt, input_path, rights_path = _write_local_case(
                base, rights_modifier=all_eval_only
            )
            with self.assertRaises(GazeTrainError) as ctx:
                pairs.prepare_local(input_path, rights_path, base / "bad", seed=17)
            self.assertIn("train", str(ctx.exception))
            self.assertFalse((base / "bad").exists())

    def test_downstream_revalidates_copied_rights_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            _records, _rights, input_path, rights_path = _write_local_case(base)
            out = base / "out"
            summary = pairs.prepare_local(input_path, rights_path, out, seed=17)
            self.assertIn("rights_sha256", summary)
            self.assertTrue((out / "rights.json").is_file())
            loaded = pairs.load_manifest(out / "pairs.jsonl", verify_pixels=False)
            self.assertEqual(len(loaded["records"]), 8)

            local_rights_path = out / "rights.json"
            local_rights = json.loads(local_rights_path.read_text(encoding="utf-8"))
            first_id = next(iter(local_rights["rights"]))
            local_rights["rights"][first_id]["status"] = "withdrawn"
            local_rights_path.write_text(
                json.dumps(local_rights), encoding="utf-8"
            )
            with self.assertRaises(GazeTrainError) as ctx:
                pairs.load_manifest(out / "pairs.jsonl", verify_pixels=False)
            self.assertIn("withdrawn", str(ctx.exception))

            local_rights["rights"][first_id]["status"] = "granted"
            local_rights["rights"][first_id]["allowed_use"] = ["eval"]
            local_rights_path.write_text(
                json.dumps(local_rights), encoding="utf-8"
            )
            with self.assertRaises(GazeTrainError):
                pairs.load_manifest(out / "pairs.jsonl", verify_pixels=False)

            local_rights_path.unlink()
            with self.assertRaises(GazeTrainError) as ctx:
                pairs.load_manifest(out / "pairs.jsonl", verify_pixels=False)
            self.assertIn("rights.json", str(ctx.exception))

    def test_rejects_bad_rights_paths_images_labels_and_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            records, rights, input_path, rights_path = _write_local_case(base)
            # missing rights_id
            bad_records = [dict(item) for item in records]
            bad_records[0]["rights_id"] = "missing-rights"
            (base / "missing.jsonl").write_text(
                "\n".join(json.dumps(item) for item in bad_records) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(GazeTrainError):
                pairs.prepare_local(base / "missing.jsonl", rights_path, base / "o1")

            # withdrawn entry
            withdrawn_rights = json.loads(json.dumps(rights))
            first_rights = next(iter(withdrawn_rights["rights"].values()))
            first_rights["status"] = "withdrawn"
            (base / "withdrawn.json").write_text(
                json.dumps(withdrawn_rights), encoding="utf-8"
            )
            with self.assertRaises(GazeTrainError) as ctx:
                pairs.prepare_local(input_path, base / "withdrawn.json", base / "o2")
            self.assertIn("withdrawn", str(ctx.exception))

            # subject mismatch
            mismatch = json.loads(json.dumps(rights))
            next(iter(mismatch["rights"].values()))["subject_id"] = "someone-else"
            (base / "mismatch.json").write_text(json.dumps(mismatch), encoding="utf-8")
            with self.assertRaises(GazeTrainError):
                pairs.prepare_local(input_path, base / "mismatch.json", base / "o3")

            # path traversal, absolute path, URL
            drive_absolute = "C:" + "\\abs.png"
            for field_value in ["../escape.png", str((base / "raw" / "human-00_neg.png").resolve()), "http://example.com/a.png", drive_absolute]:
                bad_records = [dict(item) for item in records]
                bad_records[0]["source"] = field_value
                path = base / f"path_{abs(hash(field_value))}.jsonl"
                path.write_text(
                    "\n".join(json.dumps(item) for item in bad_records) + "\n",
                    encoding="utf-8",
                )
                with self.assertRaises(GazeTrainError):
                    pairs.prepare_local(path, rights_path, base / f"o_{abs(hash(field_value))}")

            # corrupt image
            (base / "raw" / "bad.png").write_bytes(b"not an image")
            bad_records = [dict(item) for item in records]
            bad_records[0]["source"] = "raw/bad.png"
            (base / "corrupt.jsonl").write_text(
                "\n".join(json.dumps(item) for item in bad_records) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(GazeTrainError):
                pairs.prepare_local(base / "corrupt.jsonl", rights_path, base / "o_corrupt")

            # mixed dimensions
            _save_rgb(base / "raw" / "small.png", np.zeros((32, 32, 3), dtype=np.uint8))
            bad_records = [dict(item) for item in records]
            bad_records[0]["target"] = "raw/small.png"
            (base / "dims.jsonl").write_text(
                "\n".join(json.dumps(item) for item in bad_records) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(GazeTrainError):
                pairs.prepare_local(base / "dims.jsonl", rights_path, base / "o_dims")

            # kind/edit mismatch
            bad_records = [dict(item) for item in records]
            bad_records[0]["edit"] = 0
            (base / "label.jsonl").write_text(
                "\n".join(json.dumps(item) for item in bad_records) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(GazeTrainError):
                pairs.prepare_local(base / "label.jsonl", rights_path, base / "o_label")

            # edit=0 with differing pixels
            bad_records = [dict(item) for item in records]
            negative = next(item for item in bad_records if item["edit"] == 0)
            negative["target"] = records[0]["source"]
            (base / "negative.jsonl").write_text(
                "\n".join(json.dumps(item) for item in bad_records) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(GazeTrainError):
                pairs.prepare_local(base / "negative.jsonl", rights_path, base / "o_neg")

            # duplicate pair_id
            bad_records = [dict(item) for item in records]
            bad_records[1]["pair_id"] = bad_records[0]["pair_id"]
            (base / "dup.jsonl").write_text(
                "\n".join(json.dumps(item) for item in bad_records) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(GazeTrainError):
                pairs.prepare_local(base / "dup.jsonl", rights_path, base / "o_dup")

            # unknown annotation shape
            bad_records = [dict(item) for item in records]
            bad_records[0]["eye_boxes"] = [[1, 2, 3]]
            (base / "annot.jsonl").write_text(
                "\n".join(json.dumps(item) for item in bad_records) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(GazeTrainError):
                pairs.prepare_local(base / "annot.jsonl", rights_path, base / "o_annot")

        # cross-split pixel digest leakage
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            _r, _rt, input_path, rights_path = _write_local_case(base, shared_digest=True)
            with self.assertRaises(GazeTrainError) as ctx:
                pairs.prepare_local(input_path, rights_path, base / "leak", seed=17)
            self.assertIn("跨集合", str(ctx.exception))
            self.assertFalse((base / "leak").exists())


class RegionTests(unittest.TestCase):
    def test_roi_crop_mask_paste_and_input_features(self) -> None:
        rng = np.random.default_rng(3)
        base = rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
        region = regions.Region(center=(32.0, 24.0), semi_axes=(8.0, 4.0))
        self.assertTrue(region.in_bounds(64, 48))
        self.assertFalse(
            regions.Region(center=(2.0, 24.0), semi_axes=(8.0, 4.0)).in_bounds(64, 48)
        )
        crop = regions.crop_roi(base, region)
        self.assertEqual(crop.shape, (48, 96, 3))
        self.assertEqual(crop.dtype, np.float32)
        self.assertGreaterEqual(float(crop.min()), 0.0)
        self.assertLessEqual(float(crop.max()), 1.0)
        self.assertTrue(np.array_equal(crop, regions.crop_roi(base, region)))
        mask = regions.roi_mask(region)
        self.assertEqual(mask.shape, (48, 96))
        self.assertGreater(float(mask[23:25, 47:49].max()), 0.9)
        self.assertEqual(float(mask[0, 0]), 0.0)
        self.assertEqual(float(mask[-1, -1]), 0.0)
        full_mask = regions.full_ellipse_mask(region, base.shape[:2], hard=True) > 0.0
        self.assertFalse(bool(full_mask[0, 0]))
        self.assertTrue(bool(full_mask[24, 32]))

        updated = np.full((48, 96, 3), 0.73, dtype=np.float32)
        pasted = regions.paste_roi(base, updated, region)
        self.assertEqual(pasted.shape, base.shape)
        self.assertEqual(pasted.dtype, np.uint8)
        self.assertTrue(np.array_equal(pasted[~full_mask], base[~full_mask]))
        self.assertGreater(int(np.count_nonzero(np.any(pasted != base, axis=2))), 0)
        changed = np.any(pasted != base, axis=2)
        self.assertTrue(np.array_equal(changed & ~full_mask, np.zeros_like(changed)))

        # v2 residual composition: a zero delta preserves full-resolution
        # geometry detail instead of reconstructing G through the 96x48 ROI.
        geometry = rng.integers(0, 256, size=base.shape, dtype=np.uint8)
        zero_delta = np.zeros((48, 96, 3), dtype=np.float32)
        preserved = regions.paste_roi_residual(
            np.zeros_like(base), geometry, zero_delta, region
        )
        self.assertTrue(np.array_equal(preserved[~full_mask], np.zeros_like(base)[~full_mask]))
        self.assertTrue(np.array_equal(preserved[24, 32], geometry[24, 32]))
        shifted = regions.paste_roi_residual(
            np.zeros_like(base),
            geometry,
            np.full((48, 96, 3), 0.1, dtype=np.float32),
            region,
        )
        expected_center = np.clip(
            np.rint((geometry[24, 32].astype(np.float32) / 255.0 + 0.1) * 255.0),
            0.0,
            255.0,
        ).astype(np.uint8)
        self.assertTrue(np.array_equal(shifted[24, 32], expected_center))

        sample = regions.EyeSample(
            pair_id="p",
            subject_id="s",
            split="train",
            kind="small_left",
            edit=1,
            eye_index=0,
            valid=True,
            reason=None,
            moved=True,
            region=region,
            source_roi=crop.copy(),
            candidate_roi=np.clip(crop + 0.01, 0.0, 1.0).astype(np.float32),
            target_roi=np.clip(crop - 0.01, 0.0, 1.0).astype(np.float32),
            mask=mask.copy(),
        )
        features = regions.sample_input(sample)
        self.assertEqual(features.shape, (7, 48, 96))
        self.assertEqual(features.dtype, np.float32)
        self.assertTrue(
            np.array_equal(features[:3], np.transpose(sample.source_roi, (2, 0, 1)))
        )
        sample.target_roi = np.ones((48, 96, 3), dtype=np.float32)
        self.assertTrue(np.array_equal(features, regions.sample_input(sample)))
        with self.assertRaises(GazeTrainError):
            regions.sample_input(
                regions.EyeSample("p", "s", "train", "front", 0, 0, False, "no_eyes")
            )

    def test_mirror_regions_swaps_left_right_and_coordinates(self) -> None:
        left = regions.Region((20.0, 30.0), (10.0, 5.0))
        right = regions.Region((80.0, 30.0), (9.0, 4.0))
        mirrored = regions.mirror_regions([left, right], image_width=100)
        self.assertAlmostEqual(mirrored[0].center[0], 99.0 - 80.0)
        self.assertAlmostEqual(mirrored[1].center[0], 99.0 - 20.0)
        self.assertEqual(mirrored[0].semi_axes, right.semi_axes)
        self.assertEqual(mirrored[1].semi_axes, left.semi_axes)
        box_region = regions.reference_region_from_box([10.0, 20.0, 30.0, 40.0])
        self.assertEqual(box_region.center, (20.0, 30.0))
        self.assertEqual(box_region.semi_axes, (10.0, 10.0))

    def test_invalid_boundary_mismatch_and_overlap_eyes_are_not_edited(self) -> None:
        image = np.full((48, 64, 3), 200, dtype=np.uint8)

        class FakeBackend:
            def __init__(self, metadata):
                self.metadata = metadata

            def process(self, frame, request):
                return SimpleNamespace(
                    frame=Frame(frame.rgb.copy()),
                    metadata={"eyes": self.metadata},
                    reason=None,
                )

        def record():
            return {
                "pair_id": "p",
                "subject_id": "s",
                "split": "train",
                "kind": "small_left",
                "edit": 1,
            }

        def metadata_for(face, radius, region_centers=None, iris_centers=None):
            targets = canonical_eye_centers(face)
            centers = iris_centers or [
                ((targets[0][0] + targets[1][0]) / 2.0, targets[0][1]),
                (targets[1][0], targets[1][1]),
            ]
            eyes = (
                EyeDetection(iris_center=tuple(centers[0]), iris_radius=radius, confidence=0.9),
                EyeDetection(iris_center=tuple(centers[1]), iris_radius=radius, confidence=0.9),
            )
            detection = Detection(face=face, eyes=eyes, reason=None)
            region_centers = region_centers or targets
            metadata = [
                {
                    "iris_before": list(eyes[0].iris_center),
                    "region_center": list(region_centers[0]),
                    "corrected": True,
                },
                {
                    "iris_before": list(eyes[1].iris_center),
                    "region_center": list(region_centers[1]),
                    "corrected": True,
                },
            ]
            return detection, metadata

        config = load_config()
        # out-of-bounds
        face = Box(8, 4, 56, 44)
        detection, metadata = metadata_for(face, radius=30.0)
        with mock.patch.object(regions, "detect", return_value=detection):
            samples = regions.build_eye_samples(
                record(), image, image, config, backend=FakeBackend(metadata)
            )
        self.assertEqual([sample.reason for sample in samples], ["out_of_bounds", "out_of_bounds"])
        self.assertTrue(all(not sample.valid for sample in samples))
        # overlapping regions
        narrow_face = Box(24, 4, 32, 44)
        detection, metadata = metadata_for(narrow_face, radius=3.0)
        with mock.patch.object(regions, "detect", return_value=detection):
            samples = regions.build_eye_samples(
                record(), image, image, config, backend=FakeBackend(metadata)
            )
        self.assertEqual([sample.reason for sample in samples], ["overlap", "overlap"])
        # localization mismatch
        face = Box(8, 4, 56, 44)
        targets = canonical_eye_centers(face)
        detection, metadata = metadata_for(
            face,
            radius=3.0,
            region_centers=[(targets[0][0] + 8.0, targets[0][1]), (targets[1][0] + 8.0, targets[1][1])],
        )
        with mock.patch.object(regions, "detect", return_value=detection):
            samples = regions.build_eye_samples(
                record(), image, image, config, backend=FakeBackend(metadata)
            )
        self.assertEqual(
            [sample.reason for sample in samples],
            ["localization_mismatch", "localization_mismatch"],
        )

    def test_candidate_stats_missed_samples_and_t_resizing_do_not_change_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "ds"
            pairs.prepare_synthetic(out, subjects=10, seed=17)
            config = load_config()
            dataset = pairs.load_manifest(out / "pairs.jsonl", splits=["train", "val", "test"])
            samples, stats = regions.build_dataset_samples(dataset, config)
            for split in ("train", "val", "test"):
                for kind in KINDS:
                    entry = stats[split][kind]
                    self.assertEqual(entry["eyes"], entry["pairs"] * 2)
                    self.assertEqual(entry["edit"], KINDS[kind])
            self.assertGreater(stats["train"]["closed"]["detection_failed"], 0)
            self.assertGreater(stats["train"]["small_left"]["learnable"], 0)
            self.assertGreater(stats["train"]["front"]["reject"], 0)
            self.assertGreater(stats["train"]["front"]["not_edited"], 0)
            self.assertGreater(stats["train"]["large_side"]["reject"], 0)
            # 漏检样本保留在分母中（无效但仍有两个眼睛槽位）
            closed_samples = [s for s in samples if s.kind == "closed" and s.split == "train"]
            self.assertTrue(closed_samples)
            self.assertTrue(all(not s.valid for s in closed_samples))

            front_not_moved = None
            for sample in samples:
                if (
                    sample.kind == "front"
                    and sample.split == "train"
                    and sample.valid
                    and not sample.moved
                ):
                    front_not_moved = sample
                    break
            self.assertIsNotNone(front_not_moved)
            self.assertEqual(front_not_moved.edit, 0)
            self.assertTrue(front_not_moved.usable_for_network())

            positive_samples = [
                sample
                for sample in samples
                if sample.split == "train"
                and sample.kind == "small_left"
                and sample.valid
            ]
            self.assertEqual(len(positive_samples), 16)
            left, right = sorted(positive_samples[:2], key=lambda item: item.eye_index)
            self.assertLess(left.region.center[0], right.region.center[0])
            self.assertTrue(left.moved)
            features = regions.sample_input(left)
            self.assertEqual(features.shape, (7, 48, 96))
            self.assertTrue(np.all(np.isfinite(features)))
            self.assertFalse(np.array_equal(left.source_roi, left.candidate_roi))
            self.assertFalse(np.array_equal(left.candidate_roi, left.target_roi))
            left.target_roi = np.zeros_like(left.target_roi)
            self.assertTrue(np.array_equal(features, regions.sample_input(left)))

            # 仅替换目标图 T 不得改变网络输入特征 S/G/M
            entry = next(
                item
                for item in dataset["records"]
                if item["record"]["split"] == "train"
                and item["record"]["kind"] == "small_left"
            )
            record = entry["record"]
            source_rgb = pairs.load_rgb(entry["source_path"], "source")
            target_rgb = pairs.load_rgb(entry["target_path"], "target")
            altered_target = (255 - target_rgb.astype(np.int16)).astype(np.uint8)
            first = regions.build_eye_samples(
                record, source_rgb, target_rgb, config
            )
            second = regions.build_eye_samples(
                record, source_rgb, altered_target, config
            )
            for left_sample, right_sample in zip(first, second):
                self.assertEqual(left_sample.valid, right_sample.valid)
                if not left_sample.valid:
                    continue
                self.assertTrue(
                    np.array_equal(
                        regions.sample_input(left_sample),
                        regions.sample_input(right_sample),
                    )
                )
                self.assertFalse(
                    np.array_equal(left_sample.target_roi, right_sample.target_roi)
                )

            # 自定义 ROI/基线配置必须在裁剪/掩膜/输入中一致生效
            custom = copy.deepcopy(config)
            custom["roi"].update(
                {"width": 64, "height": 32, "context": 0.4, "edge_fade": 0.2}
            )
            custom["baseline"]["strength"] = 0.5
            custom_samples = regions.build_eye_samples(
                record, source_rgb, target_rgb, custom
            )
            valid_custom = [sample for sample in custom_samples if sample.valid]
            self.assertTrue(valid_custom)
            for sample in valid_custom:
                self.assertEqual(sample.source_roi.shape, (32, 64, 3))
                self.assertEqual(sample.candidate_roi.shape, (32, 64, 3))
                self.assertEqual(sample.target_roi.shape, (32, 64, 3))
                self.assertEqual(sample.mask.shape, (32, 64))
                self.assertEqual(regions.sample_input(sample).shape, (7, 32, 64))


if __name__ == "__main__":
    unittest.main()
