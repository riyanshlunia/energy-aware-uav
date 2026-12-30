"""Small deterministic checks of the mission model, independent of the saved CSV files."""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

# The replication scripts import one another as sibling modules.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "replication" / "sim"))
import experiment as sim
from learn import PRIOR, design

POLICY = {spec[0]: spec for spec in sim.SPECS}
MARGINS = {0: 0.0, 0.90: 0.25}


def mission(**changes):
    """A 4 km outbound mission with an open center lane and no disturbances."""
    scenario = sim.draw(np.random.default_rng(42), 0)
    scenario.update(
        D=4000.0,
        blocked=1,
        east=0.0,
        north=0.0,
        offset_m=0.0,
        offset_0=0.0,
        offset_p=0.0,
        delta_e=0.0,
        delta_n=0.0,
        base=1.0,
        shock=1.0,
        budget=1.5,
    )
    scenario.update(changes)
    return scenario


class MissionModelTests(unittest.TestCase):
    def test_closed_lane_and_diversion_geometry(self):
        for blocked in (-1, 0, 1):
            with self.subTest(blocked=blocked):
                length, ux, uy, *_, labels = sim.library(blocked)
                self.assertEqual(len(set(labels[:64])), 64)
                for outbound, inbound, _, _ in labels[:64]:
                    self.assertNotIn(blocked, (outbound, inbound))
                # Full plans visit the waypoint on leg three. All plans end at home.
                x = np.cumsum(length * ux, axis=1)
                y = np.cumsum(length * uy, axis=1)
                np.testing.assert_allclose(x[:64, 2], 1.0)
                np.testing.assert_allclose(y[:64, 2], 0.0, atol=1e-12)
                np.testing.assert_allclose(x[64:, 1:], 0.0, atol=1e-12)
                np.testing.assert_allclose(x[:, -1], 0.0, atol=1e-12)
                np.testing.assert_allclose(y[:, -1], 0.0, atol=1e-12)

    def test_still_air_power_units_and_distinct_rankings(self):
        s = mission()
        data = sim.features(s)
        initial, _, actual, _, _, _, _, _, labels = data
        j = labels.index((0, 0, 40, 40))
        self.assertAlmostEqual(sim.power(40), 115.514)
        self.assertAlmostEqual(initial[j, 2], 200.0)  # 8 km at 40 m/s
        self.assertAlmostEqual(initial[j, 0], 115.514 * 200 / 3600)
        self.assertAlmostEqual(actual[j].sum(), 119 * 200 / 3600)
        ref = sim.reference(s, data)
        self.assertEqual(labels[ref["energy_j"]], (0, 0, 40, 40))
        self.assertEqual(labels[ref["fast_j"]], (0, 0, 48, 48))

    def test_crosswind_and_along_track_sign(self):
        data = sim.features(mission(east=5, north=6))
        times, labels = data[3], data[-1]
        j = labels.index((0, 0, 40, 40))
        along = math.sqrt(40**2 - 6**2)
        self.assertAlmostEqual(times[j, :3].sum(), 4000 / (along + 5))
        self.assertAlmostEqual(times[j, 3:].sum(), 4000 / (along - 5))

    def test_preflight_inputs_exclude_future_weather_and_hidden_power(self):
        a = mission()
        b = mission(delta_e=-6, delta_n=3, base=1.06, shock=1.36)
        left, right = sim.features(a), sim.features(b)
        np.testing.assert_array_equal(design(a), design(b))
        np.testing.assert_array_equal(left[0], right[0])
        self.assertFalse(np.allclose(left[2], right[2]))
        self.assertEqual(
            sim.plan(left, POLICY["Static"], MARGINS),
            sim.plan(right, POLICY["Static"], MARGINS),
        )

    def test_duration_features_reconstruct_all_candidate_costs(self):
        rng = np.random.default_rng(73)
        for i in range(12):
            s = sim.draw(rng, i)
            initial = sim.features(s)[0][:64]
            hours = design(s)
            self.assertEqual(hours.shape, (64, 5))
            np.testing.assert_allclose(hours.sum(axis=1) * 3600, initial[:, 2])
            np.testing.assert_allclose(hours @ PRIOR, initial[:, 0])


class ReserveTests(unittest.TestCase):
    def setUp(self):
        # Use exactly representable energies to isolate inclusive thresholds.
        # 10 Wh on board, 2 Wh reserve, 1 Wh already spent at the fork.
        self.s = mission()
        self.data = list(sim.features(self.s))
        self.initial, self.suffix, self.actual = self.data[:3]
        self.data[7] = 10.0
        self.initial[:64, 0] = 9.0
        self.initial[0, 0] = 8.0
        self.suffix[:, 0] = 9.0
        self.suffix[0, 0] = 7.0
        self.actual[:, 0] = 1.0

    def run_policy(self, name="Adaptive"):
        return sim.record(self.s, self.data, POLICY[name], MARGINS)

    def test_equality_at_reserve_is_feasible(self):
        self.actual[0] = [1, 1, 2, 2, 2]
        row = self.run_policy()
        self.assertEqual((row["j"], row["k"], row["action"]), (0, 0, "retain"))
        self.assertEqual((row["B5"], row["violation"], row["rc"]), (2, 0, 1))

    def test_rejection_costs_nothing_and_diversions_cannot_launch(self):
        self.initial[64:, 0] = 0.01
        row = self.run_policy("Adaptive90")
        self.assertEqual(row["action"], "reject")
        self.assertEqual(row["B5"], row["B0"])
        for key in sim.EVENTS + sim.COSTS:
            self.assertEqual(row[key], 0, key)

    def test_launch_margin_does_not_apply_again_at_fork(self):
        self.initial[0, 0] = 6.0  # 7.5 Wh with the 25% margin
        self.assertEqual(self.run_policy("Adaptive90")["action"], "retain")

    def test_switch_uses_updated_forecast_without_future_consumption(self):
        self.suffix[0, 0] = 7.1
        self.suffix[3, 0] = 7.0
        self.suffix[64, 0] = 1.0  # a direct return is cheaper but unnecessary
        self.assertEqual(
            sim.plan(self.data, POLICY["Static"], MARGINS), (0, 0, "static")
        )
        for future_energy in (0.1, 100.0):
            self.actual[:, 1:] = future_energy
            self.assertEqual(
                sim.plan(self.data, POLICY["Adaptive"], MARGINS), (0, 3, "switch")
            )

    def test_diversion_is_an_arrival_but_not_a_completion(self):
        self.suffix[0, 0] = 7.1
        self.suffix[65, 0] = 7.0
        self.actual[65] = [1, 7, 0, 0, 0]
        row = self.run_policy()
        self.assertEqual((row["k"], row["action"]), (65, "abort"))
        self.assertEqual((row["home"], row["mission"], row["rc"]), (1, 0, 0))
        self.suffix[65, 0] = 7.1
        self.assertEqual(
            sim.plan(self.data, POLICY["Adaptive"], MARGINS), (0, 65, "emergency")
        )

    def test_exhaustion_prorates_last_leg_and_stops_travel(self):
        self.actual[0] = [1, 6, 6, 1, 1]  # half of leg three is affordable
        row = self.run_policy("Static")
        self.assertEqual((row["energy"], row["B5"]), (10, 0))
        self.assertEqual((row["home"], row["mission"], row["violation"]), (0, 0, 1))
        for key, legs in zip(("seconds", "distance", "exposure"), self.data[3:6]):
            self.assertAlmostEqual(row[key], legs[0, :2].sum() + 0.5 * legs[0, 2])


if __name__ == "__main__":
    unittest.main()
