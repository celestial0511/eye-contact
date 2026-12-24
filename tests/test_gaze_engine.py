from __future__ import annotations

import copy
import json
import math
import tempfile
import unittest
import warnings
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from tests._support import ROOT, make_eye_patch

from tools.gaze_train import (
    ConfigError,
    GazeTrainError,
    evaluate,
    engine,
    load_config,
    network_config_from_config,
)
from tools.gaze_train import device as device_mod
from tools.gaze_train import pairs as pairs_mod
from tools.gaze_train import regions

try:
    import torch

    HAS_TORCH = True
except Exception:  # noqa: BLE001 - base install must pass without torch
    torch = None
    HAS_TORCH = False


def _positive_pair(
    pair_id: str,
    subject: str,
    *,
    origin: str = "synthetic",
    kind: str = "small_left",
    mae_original: float = 0.2,
    mae_geometry: float = 0.15,
    mae_model: float = 0.1,
    annotated: bool = True,
    covered_eyes: int = 2,
    edited_eyes: int = 2,
    refused_eyes: int = 0,
    center: tuple[float, float, float] = (0.3, 0.2, 0.1),
    outside: int = 0,
) -> dict:
    eyes = []
    if annotated:
        for _ in range(2):
            eyes.append(
                {
                    "mae": {
                        "original": mae_original,
                        "geometry": mae_geometry,
                        "model": mae_model,
                    },
                    "center_error": {
                        "original": center[0],
                        "geometry": center[1],
                        "model": center[2],
                    },
                    "has_center_target": True,
                }
            )
    return {
        "pair_id": pair_id,
        "subject_id": subject,
        "origin": origin,
        "kind": kind,
        "edit": 1,
        "outside_changed_pixels": outside,
        "positive": {
            "annotated": annotated,
            "reference_eyes": eyes,
            "candidate_covered_eyes": covered_eyes,
            "candidate_covered": covered_eyes > 0,
            "model_refused_candidate_eyes": refused_eyes,
            "model_edited_eyes": edited_eyes,
            "outside_changed_pixels": outside,
        },
    }


def _negative_pair(
    pair_id: str,
    subject: str,
    *,
    origin: str = "synthetic",
    kind: str = "front",
    changed: bool = False,
    refused: bool = True,
    violation: bool = False,
    outside: int = 0,
) -> dict:
    return {
        "pair_id": pair_id,
        "subject_id": subject,
        "origin": origin,
        "kind": kind,
        "edit": 0,
        "outside_changed_pixels": outside,
        "negative": {
            "changed": changed,
            "refused": refused,
            "refusal_violation": violation,
            "outside_changed_pixels": outside,
        },
    }


class PureControlTests(unittest.TestCase):
    def test_config_defaults_and_validation(self) -> None:
        config = load_config()
        self.assertEqual(config["device"], "xpu:0")
        self.assertEqual(config["seed"], 17)
        self.assertEqual(config["model"]["version"], "gated-repair-v2")
        self.assertEqual(config["model"]["preprocess"], "roi-v1")
        self.assertEqual(config["data"]["subjects"], 10)
        self.assertEqual(config["train"]["batch_size"], 8)
        self.assertEqual(config["train"]["max_epochs"], 60)
        self.assertEqual(config["train"]["early_stop_patience"], 15)
        self.assertAlmostEqual(config["train"]["learning_rate"], 0.001)
        self.assertEqual(config["loss"]["gate_weight"], 1.0)
        self.assertEqual(config["loss"]["keep_weight"], 0.05)
        self.assertFalse(config["train"]["adam_foreach"])
        self.assertFalse(config["train"]["adam_fused"])
        bad = copy.deepcopy(config)
        bad["train"]["batch_size"] = 1
        from tools.gaze_train import validate_config

        with self.assertRaises(ConfigError):
            validate_config(bad)
        bad = copy.deepcopy(config)
        bad["confirm_train"] = True
        with self.assertRaises(ConfigError):
            validate_config(bad)
        bad = copy.deepcopy(config)
        bad["train"]["adam_fused"] = True
        with self.assertRaises(ConfigError):
            validate_config(bad)
        default_network_config = network_config_from_config(config)
        for mutate in (
            lambda item: item["roi"].__setitem__("context", 0.4),
            lambda item: item["roi"].__setitem__("edge_fade", 0.2),
            lambda item: item["roi"].__setitem__("width", 128),
            lambda item: item["baseline"].__setitem__("strength", 0.5),
        ):
            changed = copy.deepcopy(config)
            mutate(changed)
            validate_config(changed)
            self.assertNotEqual(
                network_config_from_config(changed), default_network_config
            )

    def test_selection_state_tie_keeps_earlier_epoch_and_early_stops(self) -> None:
        state = engine.SelectionState()
        sequence = [
            (0.30, 0.20),  # 0.50 best epoch 1
            (0.20, 0.20),  # 0.40 best epoch 2
            (0.20, 0.20),  # 0.40 tie: not improved
            (0.25, 0.20),  # 0.45 no improve 2
            (0.30, 0.20),  # 0.50 no improve 3
            (0.30, 0.20),  # 0.50 no improve 4 -> stop
        ]
        updates = [
            state.update(index + 1, positive, negative, 4)
            for index, (positive, negative) in enumerate(sequence)
        ]
        self.assertTrue(updates[0]["improved"])
        self.assertTrue(updates[1]["improved"])
        self.assertFalse(updates[2]["improved"])
        self.assertEqual(state.best_epoch, 2)
        self.assertAlmostEqual(state.best_score, 1.4)
        self.assertEqual(state.early_stop_count, 4)
        self.assertTrue(updates[-1]["should_stop"])
        self.assertEqual(state.best_metrics["positive_mae"], 0.2)
        self.assertEqual(state.best_metrics["negative_misedit_rate"], 0.2)
        for bad in [(-0.1, 0.2), (0.2, 1.1), (float("nan"), 0.2)]:
            with self.assertRaises(GazeTrainError):
                engine.SelectionState().update(1, bad[0], bad[1], 4)

    def test_selection_prefers_feasible_negative_misedit_before_mae(self) -> None:
        state = engine.SelectionState()
        first = state.update(1, 0.02, 0.20, 4)  # lower MAE, but violates ≤5%
        feasible = state.update(2, 0.06, 0.04, 4)
        better = state.update(3, 0.05, 0.049, 4)
        regressed = state.update(4, 0.04, 0.06, 4)
        self.assertGreater(first["score"], 1.0)
        self.assertTrue(feasible["improved"])
        self.assertTrue(better["improved"])
        self.assertFalse(regressed["improved"])
        self.assertEqual(state.best_epoch, 3)
        self.assertAlmostEqual(state.best_score, 0.05)
        self.assertEqual(state.best_metrics["negative_limit"], 0.05)

    def test_resume_cursor_requires_next_full_epoch(self) -> None:
        self.assertEqual(engine.resume_next_epoch(3, 20), 4)
        self.assertEqual(engine.resume_next_epoch(19, 20), 20)
        with self.assertRaises(GazeTrainError):
            engine.resume_next_epoch(20, 20)
        with self.assertRaises(GazeTrainError):
            engine.resume_next_epoch(0, 20)
        with self.assertRaises(GazeTrainError):
            engine.resume_next_epoch(1, 0)

    def test_balanced_batches_are_deterministic_and_controlled(self) -> None:
        positives = list(range(10))
        negatives = list(range(10, 17))
        batches_a = engine.make_balanced_batches(
            positives, negatives, 8, np.random.default_rng(7)
        )
        batches_b = engine.make_balanced_batches(
            positives, negatives, 8, np.random.default_rng(7)
        )
        self.assertEqual(batches_a, batches_b)
        self.assertGreater(len(batches_a), 0)
        for batch in batches_a:
            self.assertEqual(len(batch), 8)
            self.assertEqual(sum(1 for value in batch if value in positives), 4)
            self.assertEqual(sum(1 for value in batch if value in negatives), 4)
            self.assertEqual(len(set(batch)), 8)
        small = engine.make_balanced_batches(
            [0], [1, 2, 3, 4], 8, np.random.default_rng(1)
        )
        self.assertEqual(len(small), 4)
        for batch in small:
            self.assertEqual(len(batch), 2)
            self.assertEqual(batch.count(0), 1)
            self.assertEqual(sum(1 for value in batch if value in {1, 2, 3, 4}), 1)
        for args in [([], [1], 8), ([1], [], 8), ([1], [2], 1)]:
            with self.assertRaises(GazeTrainError):
                engine.make_balanced_batches(
                    args[0], args[1], args[2], np.random.default_rng(0)
                )

    def test_checkpoint_compatibility_and_weights_only_loading(self) -> None:
        config = load_config()
        expected = engine.checkpoint_expected(
            config, run_id="run-a", manifest_digest="a" * 64
        )
        self.assertEqual(expected["network_config"], network_config_from_config(config))
        self.assertEqual(expected["seed"], 17)
        state = {
            "checkpoint_schema": expected["checkpoint_schema"],
            "model_version": expected["model_version"],
            "preprocess_version": expected["preprocess_version"],
            "network_config": copy.deepcopy(expected["network_config"]),
            "data_digest": expected["data_digest"],
            "seed": expected["seed"],
            "run_id": expected["run_id"],
            "epoch": 3,
            "best_epoch": 2,
            "best_score": 0.4,
            "best_metrics": {
                "positive_mae": 0.2,
                "negative_misedit_rate": 0.2,
                "score": 0.4,
            },
            "early_stop_count": 1,
            "model_state": {"w": 1},
            "optimizer_state": {},
            "torch_rng_state": "cpu-rng",
            "sampler_rng_state": "{}",
        }
        engine.check_checkpoint_compatibility(state, expected)
        for field_name, wrong_value in [
            ("checkpoint_schema", "old-schema"),
            ("model_version", "other-model"),
            ("preprocess_version", "roi-v0"),
            ("network_config", {**expected["network_config"], "stem_channels": 99}),
            ("data_digest", "b" * 64),
            ("seed", 99),
            ("run_id", "other-run"),
        ]:
            mutated = copy.deepcopy(state)
            mutated[field_name] = wrong_value
            with self.subTest(field=field_name):
                with self.assertRaises(GazeTrainError) as ctx:
                    engine.check_checkpoint_compatibility(mutated, expected)
                self.assertIn(field_name, str(ctx.exception))
        for changed_key in ("roi_context", "roi_edge_fade", "baseline_strength"):
            mutated = copy.deepcopy(state)
            mutated["network_config"][changed_key] = 0.123
            with self.subTest(network_config=changed_key):
                with self.assertRaises(GazeTrainError) as ctx:
                    engine.check_checkpoint_compatibility(mutated, expected)
                self.assertIn("network_config", str(ctx.exception))
        missing = copy.deepcopy(state)
        del missing["data_digest"]
        with self.assertRaises(GazeTrainError):
            engine.check_checkpoint_compatibility(missing, expected)
        bad_epoch = copy.deepcopy(state)
        bad_epoch["epoch"] = 0
        with self.assertRaises(GazeTrainError):
            engine.check_checkpoint_compatibility(bad_epoch, expected)
        bad_score = copy.deepcopy(state)
        bad_score["best_score"] = float("nan")
        with self.assertRaises(GazeTrainError):
            engine.check_checkpoint_compatibility(bad_score, expected)
        bad_model = copy.deepcopy(state)
        bad_model["model_state"] = {}
        with self.assertRaises(GazeTrainError):
            engine.check_checkpoint_compatibility(bad_model, expected)

        class FakeLoader:
            def __init__(self) -> None:
                self.calls: list[dict] = []
                self.result = state
                self.error: Exception | None = None

            def load(self, path, **kwargs):
                self.calls.append({"path": path, **kwargs})
                if self.error is not None:
                    raise self.error
                return self.result

        loader = FakeLoader()
        loaded = engine.load_checkpoint_file(loader, Path("local/gaze/runs/run-a/last.pt"))
        self.assertEqual(loaded, state)
        self.assertEqual(loader.calls[0]["map_location"], "cpu")
        self.assertIs(loader.calls[0]["weights_only"], True)
        loader.error = RuntimeError("unpickling failed")
        with self.assertRaises(GazeTrainError):
            engine.load_checkpoint_file(loader, Path("local/gaze/runs/run-a/last.pt"))

    def test_augment_roi_is_paired_and_deterministic(self) -> None:
        source = np.linspace(0.0, 1.0, 48 * 96 * 3, dtype=np.float32).reshape(48, 96, 3)
        candidate = np.clip(source * 0.5 + 0.1, 0.0, 1.0)
        target = np.clip(1.0 - source, 0.0, 1.0)
        mask = np.ones((48, 96), dtype=np.float32)
        rng_a = np.random.default_rng(5)
        result_a = engine.augment_roi_arrays(source, candidate, target, mask, rng_a)
        result_b = engine.augment_roi_arrays(
            source, candidate, target, mask, np.random.default_rng(5)
        )
        for left, right in zip(result_a, result_b):
            self.assertTrue(np.array_equal(left, right))
        # verify the exact same affine/flip transform is applied to S/G/T
        rng = np.random.default_rng(5)
        flip = bool(rng.integers(0, 2))
        contrast = float(rng.uniform(0.9, 1.1))
        offset = float(rng.uniform(-0.03, 0.03))

        def apply(array):
            flipped = array[:, ::-1, :] if flip else array
            value = (flipped - 0.5) * contrast + 0.5 + offset
            value = np.clip(value, 0.0, 1.0).astype(np.float32)
            return np.ascontiguousarray(value)

        self.assertTrue(np.allclose(result_a[0], apply(source)))
        self.assertTrue(np.allclose(result_a[1], apply(candidate)))
        self.assertTrue(np.allclose(result_a[2], apply(target)))
        expected_mask = np.ascontiguousarray(mask[:, ::-1]) if flip else mask
        self.assertTrue(np.array_equal(result_a[3], expected_mask))


class EvaluationMetricTests(unittest.TestCase):
    def test_masked_mae_center_error_and_outside_mask(self) -> None:
        mask = np.array([[True, False], [False, True]])
        output = np.zeros((2, 2, 3), dtype=np.uint8)
        target = np.full((2, 2, 3), 255, dtype=np.uint8)
        self.assertAlmostEqual(evaluate.masked_rgb_mae(output, target, mask), 1.0)
        self.assertAlmostEqual(evaluate.masked_rgb_mae(output, output, mask), 0.0)
        with self.assertRaises(GazeTrainError):
            evaluate.masked_rgb_mae(output, target, np.zeros((2, 2), dtype=bool))

        region = regions.Region((16.0, 16.0), (6.0, 4.0))
        source = np.zeros((32, 32, 3), dtype=np.uint8)
        inside = source.copy()
        inside[16, 16] = (5, 0, 0)
        self.assertEqual(
            evaluate.count_changed_outside_mask(source, inside, [region]), 0
        )
        outside = source.copy()
        outside[0, 0] = (0, 7, 0)
        self.assertEqual(
            evaluate.count_changed_outside_mask(source, outside, [region]), 1
        )
        self.assertFalse(bool(evaluate.allowed_edit_mask([region], (32, 32))[0, 0]))

        patch = make_eye_patch(
            size=(160, 100),
            center=(80.0, 50.0),
            eye_axes=(45.0, 22.0),
            iris_center=(62.0, 50.0),
            iris_radius=11.0,
        )
        eye_region = regions.Region((80.0, 50.0), (45.0, 22.0))
        from eye_contact.geometry import estimate_iris

        estimate, _, _ = estimate_iris(
            patch, center=eye_region.center, semi_axes=eye_region.semi_axes
        )
        self.assertIsNotNone(estimate)
        self.assertAlmostEqual(
            evaluate.normalized_center_error(patch, eye_region, estimate.center), 0.0
        )
        self.assertGreater(
            evaluate.normalized_center_error(patch, eye_region, (80.0, 50.0)), 0.0
        )
        blank = np.full_like(patch, 200)
        self.assertIsNone(
            evaluate.normalized_center_error(blank, eye_region, (80.0, 50.0))
        )

    def test_group_report_macro_average_gate_and_empty_groups(self) -> None:
        results = [
            _positive_pair(
                "p1",
                "sub-a",
                mae_original=0.2,
                mae_geometry=0.15,
                mae_model=0.1,
                edited_eyes=1,
            ),
            _positive_pair(
                "p2",
                "sub-b",
                mae_original=0.4,
                mae_geometry=0.3,
                mae_model=0.2,
                edited_eyes=2,
            ),
            _negative_pair("n1", "sub-a", changed=False, refused=True),
            _negative_pair("n2", "sub-b", changed=True, refused=False, outside=3),
        ]
        overall = evaluate.summarize_pair_results(results)
        self.assertTrue(overall["evaluable"])
        self.assertEqual(overall["pairs"], 4)
        self.assertEqual(overall["subjects"], 2)
        positive = overall["positive"]
        self.assertAlmostEqual(positive["mae_original"], 0.3)
        self.assertAlmostEqual(positive["mae_geometry"], 0.225)
        self.assertAlmostEqual(positive["mae_model"], 0.15)
        self.assertAlmostEqual(positive["candidate_pair_coverage"], 1.0)
        self.assertAlmostEqual(positive["candidate_eye_coverage"], 1.0)
        self.assertAlmostEqual(positive["single_eye_edit_rate"], 0.5)
        self.assertAlmostEqual(positive["annotation_coverage"], 1.0)
        self.assertEqual(positive["normalized_center_error_median"]["model"], 0.1)
        negative = overall["negative"]
        self.assertEqual(negative["mis_edit_frames"], 1)
        self.assertAlmostEqual(negative["mis_edit_rate"], 0.5)
        self.assertAlmostEqual(negative["mis_edit_frame_rate"], 0.5)
        self.assertEqual(negative["refused_pairs"], 1)
        self.assertEqual(negative["outside_mask_changed_pixels"], 3)
        self.assertEqual(negative["refusal_violations"], 0)

        report = evaluate.build_evaluation_report(
            results, split="test", checkpoint_info={"run_id": "r"}
        )
        self.assertEqual(report["schema"], "gaze-eval-v1")
        self.assertTrue(report["evaluable"])
        self.assertEqual(set(report["by_kind"]), {"front", "small_left"})
        self.assertEqual(set(report["by_subject"]), {"sub-a", "sub-b"})
        self.assertEqual(report["by_origin"]["synthetic"]["pairs"], 4)
        self.assertTrue(any("自绘合成" in note for note in report["notes"]))
        front = report["by_kind"]["front"]
        self.assertTrue(front["negative"]["evaluable"])
        self.assertFalse(front["positive"]["evaluable"])
        self.assertIn("no_positive_pairs", front["positive"]["reasons"])
        self.assertFalse(front["evaluable"])

        missing = evaluate.summarize_pair_results(
            [
                _positive_pair("p1", "sub-a", annotated=False),
                _negative_pair("n1", "sub-a"),
            ]
        )
        self.assertFalse(missing["evaluable"])
        self.assertIn("missing_annotations", missing["reasons"])
        self.assertFalse(missing["positive"]["evaluable"])
        self.assertAlmostEqual(missing["positive"]["annotation_coverage"], 0.0)

        empty = evaluate.summarize_pair_results([])
        self.assertFalse(empty["evaluable"])
        self.assertIn("empty_group", empty["reasons"])
        self.assertFalse(empty["positive"]["evaluable"])
        self.assertFalse(empty["negative"]["evaluable"])

        violated = evaluate.summarize_pair_results(
            [_negative_pair("n1", "s", changed=True, refused=True, violation=True, outside=2)]
        )
        self.assertEqual(violated["negative"]["refusal_violations"], 1)
        self.assertEqual(violated["negative"]["outside_mask_changed_pixels"], 2)
        self.assertFalse(violated["evaluable"])
        self.assertIn("no_positive_pairs", violated["reasons"])

        missed = _positive_pair(
            "p-miss",
            "sub-miss",
            mae_original=0.3,
            mae_geometry=0.3,
            mae_model=0.3,
            covered_eyes=0,
            edited_eyes=0,
            refused_eyes=0,
        )
        missed_summary = evaluate.summarize_pair_results(
            [missed, _negative_pair("n-miss", "sub-miss")]
        )
        self.assertTrue(missed_summary["evaluable"])
        self.assertEqual(
            missed_summary["positive"]["candidate_covered_eyes"], 0
        )
        self.assertAlmostEqual(
            missed_summary["positive"]["mae_model"], 0.3
        )
        self.assertAlmostEqual(
            missed_summary["positive"]["candidate_pair_coverage"], 0.0
        )
        self.assertAlmostEqual(
            missed_summary["positive"]["candidate_eye_coverage"], 0.0
        )

    def test_evaluate_split_and_trusted_checkpoint_guards(self) -> None:
        config = load_config()
        with tempfile.TemporaryDirectory() as tmp:
            dummy = Path(tmp) / "best.pt"
            dummy.write_bytes(b"not-a-real-checkpoint")
            with self.assertRaises(GazeTrainError) as ctx:
                evaluate._trusted_checkpoint_path(dummy)
            self.assertIn("受信任", str(ctx.exception))
        with self.assertRaises(GazeTrainError):
            evaluate.run_evaluate(
                "pairs.jsonl", "missing.pt", "train", config, "xpu:0"
            )


@unittest.skipUnless(HAS_TORCH, "torch 未安装：跳过无更新前向纯测试")
class NoUpdateNetworkTests(unittest.TestCase):
    def test_forward_loss_refusal_and_paste_outside_mask(self) -> None:
        from tools.gaze_train import network

        config = load_config()
        model = network.build_model(config)
        self.assertIsInstance(model.dec2[-1], torch.nn.LeakyReLU)
        self.assertTrue(
            bool(torch.all(model.image_head.weight == 0).item())
        )
        self.assertTrue(bool(torch.all(model.image_head.bias == 0).item()))
        before = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
        }
        model.eval()
        inputs = torch.randn(2, 7, 48, 96)
        with torch.inference_mode():
            outputs = model(inputs)
            logit = outputs["logit"]
            residual = outputs["residual"]
            self.assertEqual(tuple(logit.shape), (2,))
            self.assertEqual(tuple(residual.shape), (2, 3, 48, 96))
            self.assertTrue(bool(torch.isfinite(logit).all().item()))
            self.assertTrue(bool(torch.isfinite(residual).all().item()))
            self.assertTrue(bool(torch.all(residual == 0).item()))
            candidate = torch.rand(2, 3, 48, 96)
            composed = network.compose_candidate(candidate, residual, 0.25)
            self.assertTrue(torch.equal(composed, candidate))
            source = torch.rand(2, 3, 48, 96)
            mask = torch.rand(2, 1, 48, 96)
            moved = torch.tensor([True, True])
            rejected, passed = network.hard_composite(
                source,
                composed,
                mask,
                torch.tensor([-20.0, -20.0]),
                moved,
                0.5,
            )
            self.assertFalse(bool(passed.any().item()))
            self.assertTrue(torch.equal(rejected, source))
            accepted, passed_mixed = network.hard_composite(
                source,
                composed,
                mask,
                torch.tensor([20.0, 20.0]),
                torch.tensor([True, False]),
                0.5,
            )
            self.assertEqual(passed_mixed.tolist(), [True, False])
            self.assertTrue(torch.equal(accepted[1], source[1]))
            expected = source[0] + mask[0] * (composed[0] - source[0])
            self.assertTrue(torch.allclose(accepted[0], expected, atol=1e-6))

            batch = {
                "source": torch.rand(2, 3, 48, 96),
                "candidate": torch.rand(2, 3, 48, 96),
                "target": torch.rand(2, 3, 48, 96),
                "mask": torch.rand(2, 1, 48, 96).clamp(min=0.01),
                "edit": torch.tensor([1.0, 0.0]),
            }
            loss, terms = network.compute_loss(outputs, batch, config)
            self.assertTrue(math.isfinite(float(loss.item())))
            self.assertEqual(
                set(terms), {"loss_roi", "loss_edge", "loss_gate", "loss_keep"}
            )
            self.assertTrue(all(math.isfinite(float(v.item())) for v in terms.values()))
            all_positive = dict(batch)
            all_positive["edit"] = torch.tensor([1.0, 1.0])
            _, positive_terms = network.compute_loss(outputs, all_positive, config)
            self.assertEqual(float(positive_terms["loss_keep"].item()), 0.0)
            empty_mask = dict(batch)
            empty_mask["mask"] = torch.zeros(2, 1, 48, 96)
            with self.assertRaises(GazeTrainError):
                network.compute_loss(outputs, empty_mask, config)
        for name, parameter in model.named_parameters():
            self.assertTrue(torch.equal(parameter.detach(), before[name]))

        base = make_eye_patch(
            size=(96, 64),
            center=(48.0, 32.0),
            eye_axes=(16.0, 8.0),
            iris_center=(40.0, 32.0),
            iris_radius=5.0,
        )
        region = regions.Region((48.0, 32.0), (12.0, 6.0))
        candidate_roi = np.full((48, 96, 3), 0.85, dtype=np.float32)
        pasted = regions.paste_roi(base, candidate_roi, region)
        hard_mask = (
            regions.full_ellipse_mask(region, base.shape[:2], hard=True) > 0.0
        )
        self.assertTrue(np.array_equal(pasted[~hard_mask], base[~hard_mask]))
        self.assertGreater(int(np.count_nonzero(np.any(pasted != base, axis=2))), 0)
        self.assertEqual(
            evaluate.count_changed_outside_mask(
                base, pasted, [region], edge_fade=0.08
            ),
            0,
        )
        # hard refusal branch in ROI space is bit-identical to source ROI
        source_roi = regions.crop_roi(base, region)
        mask_roi = regions.roi_mask(region)
        source_t = torch.from_numpy(np.transpose(source_roi, (2, 0, 1)))[None]
        candidate_t = torch.full_like(source_t, 0.85)
        mask_t = torch.from_numpy(mask_roi)[None, None]
        refused_roi, passed_roi = network.hard_composite(
            source_t,
            candidate_t,
            mask_t,
            torch.tensor([-20.0]),
            torch.tensor([True]),
            0.5,
        )
        self.assertFalse(bool(passed_roi.item()))
        self.assertTrue(torch.equal(refused_roi, source_t))


@contextmanager
def _cpu_device_stub():
    """Test-only stand-in: validates guard plumbing while running ops on CPU."""
    selection = device_mod.DeviceSelection(
        spec="xpu:0",
        index=0,
        device=torch.device("cpu"),
        name="Intel(R) Arc(TM) Graphics (test stub)",
        torch_version=str(torch.__version__),
        xpu_build="test-stub",
        device_count=1,
    )

    def assert_on_device(torch_module, tensor, device, what):
        actual = getattr(tensor, "device", None)
        if actual != device:
            raise device_mod.DeviceError(
                f"{what} 位于 {actual!r}，与测试替身设备 {device!r} 不一致"
            )

    with mock.patch.object(
        device_mod, "check_xpu", return_value=selection
    ), mock.patch.object(
        device_mod, "assert_tensor_on_device", side_effect=assert_on_device
    ):
        yield selection


@unittest.skipUnless(HAS_TORCH, "torch 未安装：跳过训练/评测替身集成测试")
class TrainingFlowIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls._tmp.name)
        cls.dataset_dir = cls.base / "dataset"
        pairs_mod.prepare_synthetic(cls.dataset_dir, subjects=3, seed=17)
        cls.pairs_path = cls.dataset_dir / "pairs.jsonl"

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _config(
        self, *, max_epochs: int = 1, patience: int = 1, batch_size: int = 2
    ) -> dict:
        config = load_config()
        config["train"]["max_epochs"] = max_epochs
        config["train"]["early_stop_patience"] = patience
        config["train"]["batch_size"] = batch_size
        return config

    def test_run_dry_run_success_report_on_cpu_stub(self) -> None:
        config = self._config()
        with _cpu_device_stub():
            report = engine.run_dry_run(
                self.pairs_path, config, "xpu:0", torch_module=torch
            )
        self.assertEqual(report["mode"], "dry-run")
        self.assertEqual(report["updates"], 0)
        self.assertFalse(report["optimizer_created"])
        self.assertFalse(report["run_dir_created"])
        self.assertTrue(report["loss_finite"])
        self.assertTrue(report["all_tensors_on_device"])
        self.assertTrue(report["parameters_unchanged"])
        self.assertTrue(report["hard_gate_refusal_unchanged"])
        self.assertEqual(report["outside_mask_changed_pixels"], 0)
        self.assertEqual(report["input_shape"][1:], [7, 48, 96])
        self.assertGreaterEqual(report["batch_size"], 2)
        self.assertEqual(
            report["accepted_eyes"] + report["refused_eyes"], report["batch_size"]
        )

    def test_run_train_validates_selects_and_evaluate_reports_sgy(self) -> None:
        config = self._config(max_epochs=1, patience=1, batch_size=2)
        runs_root = self.base / "local" / "gaze" / "runs"
        run_id = "flow-run"
        run_dir = runs_root / run_id
        with mock.patch.object(
            engine, "runs_root", return_value=runs_root
        ), _cpu_device_stub():
            summary = engine.run_train(
                self.pairs_path,
                run_id,
                config,
                "xpu:0",
                confirm_train=True,
                torch_module=torch,
            )
        self.assertEqual(summary["start_epoch"], 1)
        self.assertEqual(summary["last_epoch"], 1)
        self.assertEqual(summary["best_epoch"], 1)
        self.assertFalse(summary["early_stopped"])
        for name in (
            "config.json",
            "run.json",
            "metrics.jsonl",
            "last.pt",
            "best.pt",
        ):
            self.assertTrue((run_dir / name).is_file(), name)
        metrics = [
            json.loads(line)
            for line in (run_dir / "metrics.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        self.assertEqual(len(metrics), 1)
        self.assertIn("val_positive_mae", metrics[0])
        self.assertIn("val_negative_misedit_rate", metrics[0])
        self.assertTrue(metrics[0]["improved"])
        state = engine.load_checkpoint_file(torch, run_dir / "last.pt")
        self.assertEqual(state["network_config"], network_config_from_config(config))
        self.assertEqual(state["epoch"], 1)
        optimizer_state = state["optimizer_state"]["state"]
        self.assertTrue(optimizer_state)
        first_optimizer_entry = next(iter(optimizer_state.values()))
        for key in ("step", "exp_avg", "exp_avg_sq"):
            self.assertIn(key, first_optimizer_entry)

        with mock.patch.object(
            evaluate, "REPO_ROOT", self.base
        ), _cpu_device_stub():
            report = evaluate.run_evaluate(
                self.pairs_path,
                run_dir / "best.pt",
                "test",
                config,
                "xpu:0",
                torch_module=torch,
            )
        self.assertEqual(report["schema"], "gaze-eval-v1")
        self.assertEqual(report["split"], "test")
        self.assertTrue(report["evaluable"])
        self.assertEqual(report["overall"]["pairs"], 6)
        positive = report["overall"]["positive"]
        self.assertEqual(positive["pairs"], 3)
        self.assertEqual(positive["annotated_pairs"], 3)
        for key in ("original", "geometry", "model"):
            self.assertIsNotNone(positive[f"mae_{key}"])
        self.assertEqual(
            report["overall"]["positive_outside_mask_changed_pixels"], 0
        )
        negative = report["overall"]["negative"]
        self.assertEqual(negative["pairs"], 3)
        self.assertEqual(negative["outside_mask_changed_pixels"], 0)
        self.assertEqual(negative["refusal_violations"], 0)
        report_file = run_dir / "evaluate_test.json"
        self.assertTrue(report_file.is_file())
        written = json.loads(report_file.read_text(encoding="utf-8"))
        self.assertEqual(written["schema"], "gaze-eval-v1")

    def test_run_train_early_stop_and_resume_cursor(self) -> None:
        runs_root = self.base / "local" / "gaze" / "runs"
        run_id = "stop-run"
        run_dir = runs_root / run_id
        constant_val = {"positive_mae": 0.3, "negative_misedit_rate": 0.2}
        config = self._config(max_epochs=5, patience=1, batch_size=2)
        with mock.patch.object(
            engine, "runs_root", return_value=runs_root
        ), mock.patch.object(
            engine, "_run_validation", return_value=constant_val
        ), _cpu_device_stub():
            summary = engine.run_train(
                self.pairs_path,
                run_id,
                config,
                "xpu:0",
                confirm_train=True,
                torch_module=torch,
            )
        self.assertTrue(summary["early_stopped"])
        self.assertEqual(summary["best_epoch"], 1)
        self.assertEqual(summary["last_epoch"], 2)
        metrics = [
            json.loads(line)
            for line in (run_dir / "metrics.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        self.assertEqual(len(metrics), 2)
        self.assertTrue(metrics[0]["improved"])
        self.assertFalse(metrics[1]["improved"])
        self.assertTrue(metrics[1]["should_stop"])

        config_two = self._config(max_epochs=2, patience=1, batch_size=2)
        with mock.patch.object(
            engine, "runs_root", return_value=runs_root
        ), mock.patch.object(
            engine, "_run_validation", return_value=constant_val
        ), _cpu_device_stub():
            with self.assertRaises(GazeTrainError) as ctx:
                engine.run_train(
                    self.pairs_path,
                    run_id,
                    config_two,
                    "xpu:0",
                    resume=run_dir / "last.pt",
                    confirm_train=True,
                    torch_module=torch,
                )
        self.assertIn("下一完整轮", str(ctx.exception))

        config_three = self._config(max_epochs=3, patience=1, batch_size=2)
        with mock.patch.object(
            engine, "runs_root", return_value=runs_root
        ), mock.patch.object(
            engine, "_run_validation", return_value=constant_val
        ), _cpu_device_stub():
            resumed = engine.run_train(
                self.pairs_path,
                run_id,
                config_three,
                "xpu:0",
                resume=run_dir / "last.pt",
                confirm_train=True,
                torch_module=torch,
            )
        self.assertEqual(resumed["start_epoch"], 3)
        self.assertEqual(resumed["last_epoch"], 3)
        self.assertEqual(resumed["best_epoch"], 1)
        self.assertTrue(resumed["early_stopped"])

    def test_run_train_cleans_new_run_dir_when_first_update_fails(self) -> None:
        runs_root = self.base / "local" / "gaze" / "runs"
        config = self._config()
        with mock.patch.object(
            engine, "runs_root", return_value=runs_root
        ), mock.patch.object(
            engine,
            "collate_samples",
            side_effect=GazeTrainError("injected batch failure"),
        ), _cpu_device_stub():
            with self.assertRaises(GazeTrainError) as ctx:
                engine.run_train(
                    self.pairs_path,
                    "fail-run",
                    config,
                    "xpu:0",
                    confirm_train=True,
                    torch_module=torch,
                )
        self.assertIn("injected", str(ctx.exception))
        self.assertFalse((runs_root / "fail-run").exists())

    def test_model_outputs_for_pair_rejects_fallback_warning_and_wraps_oom(
        self,
    ) -> None:
        from tools.gaze_train import network

        config = self._config()
        region = regions.Region((24.0, 24.0), (8.0, 4.0))
        sample = regions.EyeSample(
            pair_id="p",
            subject_id="s",
            split="test",
            kind="small_left",
            edit=1,
            eye_index=0,
            valid=True,
            reason=None,
            moved=True,
            region=region,
            source_roi=np.zeros((48, 96, 3), dtype=np.float32),
            candidate_roi=np.ones((48, 96, 3), dtype=np.float32),
            target_roi=np.ones((48, 96, 3), dtype=np.float32),
            mask=np.ones((48, 96), dtype=np.float32),
        )

        class WarningModel:
            def __call__(self, inputs):
                warnings.warn("operator fallback to CPU")
                count = inputs.shape[0]
                return {
                    "logit": torch.zeros(count),
                    "residual": torch.zeros(
                        count, 3, inputs.shape[2], inputs.shape[3]
                    ),
                }

        class FailingModel:
            def __call__(self, inputs):
                raise RuntimeError("XPU out of memory")

        with _cpu_device_stub():
            with self.assertRaises(device_mod.DeviceError) as ctx:
                evaluate.model_outputs_for_pair(
                    torch_module=torch,
                    model=WarningModel(),
                    model_config=config,
                    network_module=network,
                    device=torch.device("cpu"),
                    samples=[sample],
                    threshold=0.5,
                )
            self.assertIn("回退", str(ctx.exception))
            with self.assertRaises(device_mod.DeviceError) as ctx:
                evaluate.model_outputs_for_pair(
                    torch_module=torch,
                    model=FailingModel(),
                    model_config=config,
                    network_module=network,
                    device=torch.device("cpu"),
                    samples=[sample],
                    threshold=0.5,
                )
            self.assertIn("显存", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
