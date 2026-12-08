"""Regression checks for CPU50 prefix truncation and limited dense proofs."""

import unittest

import numpy as np

from scripts.l1_planner import load_l1_config, make_l1_planner


class L1AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.planner = make_l1_planner(load_l1_config(cpu_kernel="numpy"))

    def test_first_chunk_honors_minimum_even_with_skewed_quotas(self):
        ids = np.repeat(np.arange(4), [488, 8, 8, 8])
        direct = [1, 488]
        order = self.planner.stream_order({"ids": ids}, direct)
        charged = np.r_[direct, order[:30]]
        np.testing.assert_array_equal(np.bincount(ids[charged]), [8] * 4)
        np.testing.assert_array_equal(np.sort(np.r_[direct, order]), np.arange(512))

    def test_budget_after_retained_check_leaves_room_for_a_sampled_candidate(self):
        candidates = [{"mode": mode} for mode in ("left", "right", "brake")]
        backup = self.planner._l1_backup_candidate = candidates[-1]
        for used in (0, 1):
            with self.subTest(retained_validations=used):
                direct = self.planner.schedule_direct_proofs(candidates, used)
                self.assertIs(direct[0], backup)
                self.assertLessEqual(len(direct) + used, 2)
                self.assertCountEqual([c["mode"] for c in direct + self.planner._deferred_seeds],
                                      ["brake", "left", "right"])

    def test_single_observed_escape_shares_a_contested_slot_with_adaptive_candidates(self):
        backup = self.planner._l1_backup_candidate = {"mode": "brake"}
        escape = {"mode": "right", "observed_only_open_side": True}
        proposals = [escape, {"mode": "left"}, backup]
        for expected in ([backup, escape], [backup], [backup, escape]):
            self.assertEqual(self.planner.schedule_direct_proofs(proposals, 1), expected)
