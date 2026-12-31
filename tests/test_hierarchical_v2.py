import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from strokefill3d.hierarchical_rf.cli import _matches_prepared
from strokefill3d.hierarchical_rf.contralateral import calibrate_intensity, make_component_reference
from strokefill3d.hierarchical_rf.guide import roi_hidden
from strokefill3d.hierarchical_rf.infer import inpaint_prepared
from strokefill3d.normal_prior.assets import ASSETS, sha256

V2 = Path(__file__).resolve().parents[1] / "experiments" / "hierarchical_rf_v2"
sys.path.insert(0, str(V2))
import remask_bank  # noqa: E402


def ball(shape, center, radius):
    grid = np.indices(shape)
    return sum((g - c) ** 2 for g, c in zip(grid, center)) <= radius ** 2


class ComponentMirrorTest(unittest.TestCase):
    def setUp(self):
        self.shape = (61, 40, 40)
        self.brain = ball(self.shape, (30, 20, 20), 19)
        rng = np.random.default_rng(0)
        self.image = np.where(self.brain, rng.uniform(-0.5, 0.5, self.shape), -1).astype(np.float32)

    def test_one_sided_component_with_intact_mirror_is_guided(self):
        missing = ball(self.shape, (18, 20, 20), 7) & self.brain
        observed = self.brain & ~missing
        reference, guided, records = make_component_reference(self.image, observed, missing, min_voxels=100)
        self.assertIsNotNone(reference)
        self.assertTrue(records[0]["guided"])
        _, weight, _ = reference
        self.assertTrue(np.all(weight[~guided] == 0))
        self.assertTrue(np.any(weight[guided] > 0))

    def test_midline_and_small_components_are_not_guided(self):
        midline = ball(self.shape, (30, 20, 20), 7) & self.brain
        small = ball(self.shape, (45, 10, 20), 2) & self.brain
        missing = midline | small
        reference, guided, records = make_component_reference(
            self.image, self.brain & ~missing, missing, min_voxels=100)
        self.assertIsNone(reference)
        self.assertFalse(guided.any())
        self.assertEqual({r["guided"] for r in records}, {False})

    def test_calibration_accepts_a_subset_region(self):
        missing = ball(self.shape, (18, 20, 20), 7) & self.brain
        observed = self.brain & ~missing
        result = np.where(missing, -0.8, self.image).astype(np.float32)
        depth = np.zeros(self.shape)
        report = calibrate_intensity(result, self.image, observed, missing, depth, -1.0, 1.0)
        self.assertIn("applied", report)


class GuidePolicyTest(unittest.TestCase):
    def test_v2_keeps_background_visible(self):
        missing = np.zeros((4, 4, 4), bool)
        missing[1, 1, 1] = True
        brain = np.zeros_like(missing)
        brain[1:3, 1:3, 1:3] = True
        np.testing.assert_array_equal(roi_hidden(missing, brain, policy="v2", full_guide=False), missing)
        self.assertTrue(roi_hidden(missing, brain, policy="v1", full_guide=False)[0, 0, 0])


class InferenceOptionTest(unittest.TestCase):
    def test_component_guidance_is_the_default(self):
        import inspect
        self.assertEqual(inspect.signature(inpaint_prepared).parameters["contralateral_mode"].default, "component")
        source = (Path(__file__).parents[1] / "src/strokefill3d/hierarchical_rf/cli.py").read_text()
        self.assertIn('choices=["whole", "component", "off"], default="component"', source)

    def test_invalid_options_fail_before_any_file_is_read(self):
        for options in ({"stage3_endpoint_step": 9}, {"stage3_endpoint_step": 21},
                        {"stage2_endpoint_step": 20}, {"coarse_readout": 1.0},
                        {"contralateral_mode": "mirror"}):
            with self.assertRaises(ValueError):
                inpaint_prepared("/nonexistent", "/nonexistent/out.nii.gz", **options)


class PreparedReuseTest(unittest.TestCase):
    def test_dropping_a_reviewed_brain_mask_is_not_a_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            files = {}
            for name in ("t1", "lesion", "brain"):
                files[name] = tmp / f"{name}.nii.gz"
                files[name].write_bytes(name.encode())
            prepared = tmp / "prepared"
            prepared.mkdir()
            inputs = {str(files[n].resolve()): sha256(files[n]) for n in files}
            inputs["/cache/template.nii.gz"] = ASSETS["template"][2]
            inputs["/cache/template_mask.nii.gz"] = ASSETS["template_mask"][2]
            (prepared / "preprocessing.json").write_text(json.dumps({
                "input_files": inputs, "lesion_labels": [1, 2],
                "brain_extraction": {"method": "provided_mask"}}))
            args = SimpleNamespace(image=str(files["t1"]), lesion_mask=str(files["lesion"]),
                                   brain_mask=str(files["brain"]), template=None, template_mask=None,
                                   labels=[2, 1])
            self.assertTrue(_matches_prepared(args, prepared))
            args.brain_mask = None
            self.assertFalse(_matches_prepared(args, prepared))


class MaskPlacementTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        center = np.array(remask_bank.SHAPE) // 2 + np.array([0, 10, 5])
        cls.brain = ball(remask_bank.SHAPE, center, 70)
        cls.injury = ball(remask_bank.SHAPE, center + np.array([-25, 0, 10]), 15)
        cls.shell = cls.brain & ~remask_bank.binary_erosion(cls.brain, iterations=8)

    def test_classes_respect_size_injury_and_span(self):
        rng = np.random.default_rng(3)
        for mask_class in ("deep_grey", "cortical", "bilateral"):
            mask = remask_bank.propose(mask_class, self.brain, self.injury, self.shell, [], rng)
            self.assertIsNotNone(mask, mask_class)
            lo, hi = remask_bank.CLASS_SPECS[mask_class][:2]
            self.assertTrue(lo <= mask.sum() <= hi, mask_class)
            self.assertFalse(np.any(mask & self.injury), mask_class)
            self.assertFalse(np.any(mask & ~self.brain), mask_class)
            self.assertTrue(remask_bank.components_ok(mask), mask_class)
        self.assertGreaterEqual(remask_bank.label(mask)[1], 2)

    def test_drop_fragments_removes_slivers(self):
        mask = np.zeros((40, 40, 40), bool)
        mask[5:25, 5:25, 5:25] = True
        mask[35, 35, 35] = True
        cleaned = remask_bank.drop_fragments(mask)
        self.assertFalse(cleaned[35, 35, 35])
        self.assertEqual(int(cleaned.sum()), 20 ** 3)


if __name__ == "__main__":
    unittest.main()
