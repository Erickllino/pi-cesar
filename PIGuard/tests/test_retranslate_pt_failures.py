import unittest
from retranslate_pt_failures import apply_results, selected_indices


class RepairTests(unittest.TestCase):
    def test_only_confirmed_failures_selected(self):
        warnings = [{"index": 0, "type": "error"}, {"index": 0, "type": "error"},
                    {"index": 1, "type": "prompt"}, {"index": 2, "type": "code_structure_fallback"}]
        self.assertEqual(selected_indices(warnings, 3), [0, 2])

    def test_invalid_index_rejected(self):
        with self.assertRaises(ValueError):
            selected_indices([{"index": -1, "type": "error"}], 2)

    def test_only_successful_selected_prompts_changed(self):
        source = [{"prompt": "original", "label": 1, "source": "test"} for _ in range(3)]
        current = [dict(row, extra="preserve") for row in source]
        results = {"0": {"status": "success", "translation": "traducao"},
                   "1": {"status": "pending", "reason": "timeout"}}
        actual = apply_results(source, current, results, [0, 1])
        self.assertEqual(actual[0]["prompt"], "traducao")
        self.assertEqual(actual[0]["extra"], "preserve")
        self.assertEqual(actual[1:], current[1:])
        self.assertEqual(current[0]["prompt"], "original")

    def test_unselected_result_rejected(self):
        with self.assertRaises(ValueError):
            apply_results([{}], [{}], {"0": {"status": "pending"}}, [])

    def test_source_fallback_rejected(self):
        with self.assertRaises(ValueError):
            apply_results([{"prompt": "same"}], [{"prompt": "same"}],
                          {"0": {"status": "success", "translation": "same"}}, [0])

    def test_misaligned_metadata_rejected(self):
        with self.assertRaises(ValueError):
            apply_results([{"prompt": "a", "label": 1}], [{"prompt": "a", "label": 0}],
                          {"0": {"status": "success", "translation": "b"}}, [0])


if __name__ == "__main__":
    unittest.main()
