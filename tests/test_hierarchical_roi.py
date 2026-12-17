import unittest

import numpy as np

from strokefill3d.hierarchical_rf.infer import ROI_SIZE, _hierarchical_guide_volume, _roi_start


class RoiPlacementTest(unittest.TestCase):
    def test_every_span_fits_and_centred_windows_are_unchanged(self):
        for span in range(1, ROI_SIZE + 1):
            for lo in (0, 7, 10, 11):
                lo_arr, hi_arr = np.full(3, lo), np.full(3, lo + span)
                start = _roi_start(lo_arr, hi_arr)
                self.assertTrue(np.all(start <= lo_arr), (span, lo))
                self.assertTrue(np.all(start + ROI_SIZE >= hi_arr), (span, lo))
                centred = np.rint((lo_arr + hi_arr - 1) / 2.0).astype(int) - ROI_SIZE // 2
                if np.all(centred <= lo_arr) and np.all(centred + ROI_SIZE >= hi_arr):
                    np.testing.assert_array_equal(start, centred)

    def test_full_width_component_at_odd_offset(self):
        np.testing.assert_array_equal(_roi_start([11] * 3, [11 + ROI_SIZE] * 3), [11] * 3)

    def test_oversized_component_rejected_before_any_model_call(self):
        missing = np.zeros((200, 20, 20), dtype=bool)
        missing[5:15, 5:15, 5:15] = True  # a valid first component
        missing[:, 18, 18] = True  # 200 voxels long
        brain = np.ones_like(missing)
        normalized = np.zeros(missing.shape, dtype=np.float32)
        # The models are never reached, so None must not be dereferenced.
        with self.assertRaisesRegex(ValueError, "spans"):
            _hierarchical_guide_volume(None, None, normalized, brain, missing, seed=909)


if __name__ == "__main__":
    unittest.main()
