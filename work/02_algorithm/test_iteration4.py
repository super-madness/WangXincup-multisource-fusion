"""Regression checks for the new grouping and association contracts."""

import unittest

import numpy as np
import pandas as pd

from b04_pipeline import segment_observations
from fusion_v4 import assign_joint, group_unlinked, guard_existing
from state_v4 import chain_codes, features


def chain(name, platform, rows=100, candidates=()):
    return {"id": name, "platform": platform, "rows": np.arange(rows), "start": 0., "end": 10.,
            "band": 9, "scores": np.array([1., 0.]), "label": "R01", "segments": [],
            "candidates": [{"track_id": t, "support": 1., "support_windows": 20,
                            "median_error_deg": e} for t, e in candidates]}


class AssociationTests(unittest.TestCase):
    def test_overlapping_chains_use_alternative_tracks(self):
        a = chain("a", "p1", candidates=[("t1", .1), ("t2", .3)])
        b = chain("b", "p1", candidates=[("t1", .2)])
        groups = assign_joint([a, b])
        self.assertEqual([c["id"] for c in groups["track_t1"]], ["b"])
        self.assertEqual([c["id"] for c in groups["track_t2"]], ["a"])

    def test_multiple_platforms_may_observe_the_same_track(self):
        groups = assign_joint([chain("a", "p1", candidates=[("t1", .1)]),
                               chain("b", "p2", candidates=[("t1", .2)])])
        self.assertEqual(len(groups["track_t1"]), 2)

    def test_class_alone_does_not_merge_overlapping_targets(self):
        self.assertEqual(len(group_unlinked([chain("a", "p1"), chain("b", "p1")])), 2)

    def test_second_pass_conflict_keeps_all_pulses(self):
        a, b = chain("a", "p1", 100), chain("b", "p1", 50)
        groups = guard_existing([a, b], {"track_t1": [a, b]})
        self.assertEqual(len(groups["track_t1"]), 1)
        self.assertEqual(sum(len(c["rows"]) for members in groups.values() for c in members), 150)


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.obs = pd.DataFrame({"platform_id": ["p1"] * 100, "time": np.arange(100) / 1000,
                                 "toa": np.arange(100) * 1000., "doa": np.tile([359.9, .1], 50),
                                 "sensor_lontitude": [120.] * 100, "sensor_latitude": [25.] * 100,
                                 "param1": [9000.] * 100, "param2": [2.] * 100, "param3": [10.] * 100})

    def test_bearings_wrap_around_north(self):
        segments = segment_observations(self.obs)
        self.assertEqual(sum(len(s.rows) for values in segments.values() for s in values), len(self.obs))
        for values in segments.values():
            for s in values:
                self.assertLess(min(s.angle, 360 - s.angle), 1.)

    def test_grouping_and_features_ignore_truth_columns(self):
        poisoned = self.obs.assign(target_id="unrelated", target_class="R08", target_state="2")
        a, b = chain_codes(self.obs), chain_codes(poisoned)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(features(self.obs, a, "multiscale"),
                                   features(poisoned, b, "multiscale"), equal_nan=True)

    def test_group_boundaries_have_no_previous_pulse_gap(self):
        groups = np.repeat([0, 1], 50)
        matrix = features(self.obs, groups, "aligned")
        self.assertTrue(np.isnan(matrix[0, 3]))
        self.assertTrue(np.isnan(matrix[50, 3]))


if __name__ == "__main__":
    unittest.main()
