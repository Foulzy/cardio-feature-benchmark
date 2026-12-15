import unittest

from benchmark_ui import demo_result, normalize_result


class NormalizeResultTests(unittest.TestCase):
    def test_demo_matches_shared_contract(self):
        view = normalize_result(demo_result())
        self.assertEqual(view.mode, "demo")
        self.assertEqual(len(view.rankings), 9)
        self.assertEqual(dict(view.config), {})
        self.assertEqual({row.method for row in view.rankings}, {"mdi", "permutation", "mdi_oob"})

    def test_rejects_mismatched_feature_sets(self):
        result = demo_result()
        result["rankings"] = result["rankings"][:-1]
        with self.assertRaisesRegex(ValueError, "одинаковый набор"):
            normalize_result(result)

    def test_accepts_undefined_spearman(self):
        result = demo_result()
        result["spearman"] = None
        self.assertIsNone(normalize_result(result).spearman)

    def test_rejects_duplicate_method_feature_pair(self):
        result = demo_result()
        result["rankings"].append(result["rankings"][0])
        with self.assertRaisesRegex(ValueError, "Повтор признака"):
            normalize_result(result)

    def test_rejects_nonfinite_rank(self):
        result = demo_result()
        result["rankings"][0]["rank"] = float("nan")
        with self.assertRaisesRegex(ValueError, "конечным числом"):
            normalize_result(result)


if __name__ == "__main__":
    unittest.main()
