import unittest

from model import normalize_symptom_inputs, normalize_transcript_and_suggest, predict_from_symptoms


class ModelBehaviorTests(unittest.TestCase):
    def test_normalize_symptom_inputs_removes_placeholder_and_duplicates(self):
        raw = ["back_pain", "Select an option", "back_pain", "dizziness", ""]
        normalized = normalize_symptom_inputs(raw)
        self.assertEqual(normalized, ["back_pain", "dizziness"])

    def test_prediction_is_stateless_across_calls(self):
        first = predict_from_symptoms(["back_pain"])
        second = predict_from_symptoms(["dizziness"])

        self.assertIn("Back Pain", first["matched_symptoms"])
        self.assertNotIn("Back Pain", second["matched_symptoms"])
        self.assertIn("Dizziness", second["matched_symptoms"])

    def test_transcript_normalization_returns_candidates(self):
        result = normalize_transcript_and_suggest("I have loose motions and runny nose")

        self.assertIn("normalized_text", result)
        self.assertIn("symptom_candidates", result)
        self.assertTrue(isinstance(result["needs_confirmation"], bool))
        self.assertGreaterEqual(len(result["symptom_candidates"]), 1)


if __name__ == "__main__":
    unittest.main()
