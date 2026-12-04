import json
import math
import pathlib
import random
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "build"))

import build_binding
from stats_correction import (
    annotate_grid_cells,
    bh_adjust,
    holm_adjust,
    min_controls_for_alpha,
    permutation_pvalue,
    two_sided_z_pvalue,
)


class StatsCorrectionTests(unittest.TestCase):
    def test_boundary_and_validation_cases(self):
        self.assertEqual(bh_adjust([]), [])
        self.assertEqual(holm_adjust([]), [])
        self.assertEqual(bh_adjust([0.037]), [0.037])
        self.assertEqual(holm_adjust([0.037]), [0.037])
        self.assertEqual(bh_adjust([0.0, 0.0, 0.0]), [0.0, 0.0, 0.0])
        self.assertEqual(holm_adjust([0.0, 0.0, 0.0]), [0.0, 0.0, 0.0])
        self.assertEqual(bh_adjust([1.0, 1.0]), [1.0, 1.0])
        self.assertEqual(holm_adjust([1.0, 1.0]), [1.0, 1.0])
        for bad in ([-0.001], [1.001], [math.nan], [math.inf]):
            with self.assertRaises(ValueError):
                bh_adjust(bad)
            with self.assertRaises(ValueError):
                holm_adjust(bad)

    def test_textbook_values_and_ties(self):
        # Raw p: [0.01, 0.04, 0.03, 0.005] -> sorted: 0.005 (r1), 0.01 (r2), 0.03 (r3), 0.04 (r4)
        # BH:    r1: 0.005*4/1=0.02, r2: 0.01*4/2=0.02, r3: 0.03*4/3=0.04, r4: 0.04*4/4=0.04
        # Holm:  r1: 0.005*4=0.02, r2: max(0.02, 0.01*3)=0.03, r3: max(0.03, 0.03*2)=0.06, r4: max(0.06, 0.04*1)=0.06
        ps = [0.01, 0.04, 0.03, 0.005]
        bh = bh_adjust(ps)
        hm = holm_adjust(ps)
        for got, exp in zip(bh, [0.02, 0.04, 0.04, 0.02]):
            self.assertAlmostEqual(got, exp, places=12)
        for got, exp in zip(hm, [0.03, 0.06, 0.06, 0.02]):
            self.assertAlmostEqual(got, exp, places=12)

        # Tied p-values must receive identical adjusted values
        tied = [0.02, 0.5, 0.02, 0.02]
        bh_t = bh_adjust(tied)
        hm_t = holm_adjust(tied)
        self.assertEqual(bh_t[0], bh_t[2])
        self.assertEqual(bh_t[0], bh_t[3])
        self.assertEqual(hm_t[0], hm_t[2])
        self.assertEqual(hm_t[0], hm_t[3])

    def test_realistic_56x21_grid_monotonicity_ordering_and_permutation_invariance(self):
        rng = random.Random(20261204)
        n_rows, n_cols = 56, 21
        m = n_rows * n_cols  # 1,176 cells
        # Mix of strong effects (tiny p), borderline effects, and null uniform(0, 1) p-values
        raw_ps = []
        cells = {}
        for r in range(n_rows):
            for c in range(n_cols):
                idx = r * n_cols + c
                if idx % 7 == 0:
                    score, se = rng.uniform(0.15, 0.8), rng.uniform(0.02, 0.05)
                elif idx % 13 == 0:
                    score, se = -rng.uniform(0.08, 0.25), rng.uniform(0.02, 0.05)
                else:
                    score, se = rng.gauss(0.0, 0.03), 0.03
                p = two_sided_z_pvalue(score, se)
                raw_ps.append(p)
                cells[f"m{r}|col{c}|0shot|all"] = {
                    "score": round(score, 4),
                    "se": round(se, 4),
                    "state": "above" if score > 1.96 * se else ("below" if score < -1.96 * se else "at"),
                }

        bh = bh_adjust(raw_ps)
        hm = holm_adjust(raw_ps)
        self.assertEqual(len(bh), m)
        self.assertEqual(len(hm), m)

        # Chain inequality: 0 <= p <= bh <= holm <= min(1, m * p) <= 1
        for p, q, h in zip(raw_ps, bh, hm):
            self.assertGreaterEqual(q, p - 1e-15)
            self.assertGreaterEqual(h, q - 1e-15)
            self.assertLessEqual(h, min(1.0, m * p) + 1e-12)
            self.assertLessEqual(h, 1.0)

        # Monotonicity under raw p ordering
        order = sorted(range(m), key=lambda i: raw_ps[i])
        for a, b in zip(order, order[1:]):
            self.assertLessEqual(bh[a], bh[b] + 1e-15)
            self.assertLessEqual(hm[a], hm[b] + 1e-15)

        # Permutation invariance
        perm = list(range(m))
        rng.shuffle(perm)
        bh_perm = bh_adjust([raw_ps[i] for i in perm])
        hm_perm = holm_adjust([raw_ps[i] for i in perm])
        for pos, orig in enumerate(perm):
            self.assertAlmostEqual(bh_perm[pos], bh[orig], places=12)
            self.assertAlmostEqual(hm_perm[pos], hm[orig], places=12)

        # Grid annotation diagnostic: Holm <= BH <= raw badge counts, non-destructive when in_place=False
        snap = json.dumps(cells, sort_keys=True)
        summary = annotate_grid_cells(cells, alpha=0.05, in_place=False)
        self.assertEqual(json.dumps(cells, sort_keys=True), snap)
        self.assertEqual(summary["n_tested"], m)
        badges = summary["badges"]
        self.assertLessEqual(badges["holm_above"], badges["bh_above"])
        self.assertLessEqual(badges["holm_below"], badges["bh_below"])
        self.assertLessEqual(badges["bh_above"], badges["raw_above"])
        self.assertLessEqual(badges["bh_below"], badges["raw_below"])

    def test_permutation_pvalue_and_ablate2_matrix_integration(self):
        # 3 random seeds (like ablate2): min_p = 1/4 = 0.25 -> cannot reject at 0.05
        res3 = permutation_pvalue(-0.35, [-0.01, 0.02, -0.005], alternative="less", alpha=0.05)
        self.assertEqual(res3["n_controls"], 3)
        self.assertEqual(res3["n_extreme"], 0)
        self.assertAlmostEqual(res3["p"], 0.25)
        self.assertAlmostEqual(res3["min_p"], 0.25)
        self.assertEqual(res3["min_controls"], 19)
        self.assertFalse(res3["can_reject"])

        # 19 random seeds: min_p = 1/20 = 0.05 -> can reject at 0.05
        self.assertEqual(min_controls_for_alpha(0.05), 19)
        res19 = permutation_pvalue(0.40, [0.01 * i for i in range(-9, 10)], alternative="two-sided", alpha=0.05)
        self.assertEqual(res19["n_controls"], 19)
        self.assertEqual(res19["n_extreme"], 0)
        self.assertAlmostEqual(res19["p"], 0.05)
        self.assertTrue(res19["can_reject"])

        with self.assertRaises(ValueError):
            permutation_pvalue(0.1, [])
        with self.assertRaises(ValueError):
            permutation_pvalue(0.1, [0.0], alternative="invalid")

        # Integration with build_binding.matrix(): default omits 'perm', include_stats=True adds it
        rows = [
            {"condition": "base", "accuracy": 0.90, "margin": 2.0, "n": 100},
            {"condition": "attr_pos100", "accuracy": 0.50, "margin": 0.2, "n_neurons": 100},
            {"condition": "random:attr_pos100:0", "accuracy": 0.89, "margin": 1.9, "n_neurons": 100},
            {"condition": "random:attr_pos100:1", "accuracy": 0.91, "margin": 2.0, "n_neurons": 100},
            {"condition": "random:attr_pos100:2", "accuracy": 0.88, "margin": 1.8, "n_neurons": 100},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "ablate2_attr.jsonl"
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            m_plain = build_binding.matrix(p)
            self.assertNotIn("perm", m_plain["attr_pos100"])
            m_stats = build_binding.matrix(p, include_stats=True)
            self.assertIn("perm", m_stats["attr_pos100"])
            self.assertAlmostEqual(m_stats["attr_pos100"]["perm"]["p"], 0.25)
            self.assertFalse(m_stats["attr_pos100"]["perm"]["can_reject"])

    def test_real_built_atlas_grid_if_present(self):
        atlas_path = REPO / "data" / "built" / "atlas.json"
        if not atlas_path.exists():
            self.skipTest("data/built/atlas.json not present")
        atlas = json.loads(atlas_path.read_text())
        summary = annotate_grid_cells(atlas["cells"], alpha=0.05, in_place=False)
        self.assertGreater(summary["n_tested"], 500)
        b = summary["badges"]
        self.assertLessEqual(b["holm_above"], b["bh_above"])
        self.assertLessEqual(b["holm_below"], b["bh_below"])


if __name__ == "__main__":
    unittest.main()
