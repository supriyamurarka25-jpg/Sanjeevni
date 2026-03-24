import unittest
from unittest.mock import patch

from app import app


class AppRouteTests(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        self.client = app.test_client()

    def test_get_disease_detection_page(self):
        response = self.client.get("/disease_detection")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Smart Symptom Checker", response.data)

    @patch("app._ai_request", return_value=None)
    def test_post_preserves_selected_symptoms(self, _mock_ai):
        payload = {
            "s1": "back_pain",
            "s2": "dizziness",
            "s3": "Select an option",
            "s4": "Select an option",
            "s5": "Select an option",
        }
        response = self.client.post("/disease_detection", data=payload)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'value="back_pain" selected', response.data)
        self.assertIn(b'value="dizziness" selected', response.data)
        self.assertIn(b"Predicted Condition", response.data)

    def test_reset_route_redirects(self):
        response = self.client.get("/disease_detection/reset")
        self.assertEqual(response.status_code, 302)
        self.assertIn("/disease_detection", response.location)

    def test_stt_normalize_empty_transcript(self):
        response = self.client.post("/stt/normalize", json={"transcript": ""})
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertEqual(data["error"], "Transcript is empty.")

    def test_stt_normalize_with_transcript(self):
        response = self.client.post("/stt/normalize", json={"transcript": "I have loose motion"})
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertIn("normalized_text", data)
        self.assertIn("symptom_candidates", data)
        self.assertIn("needs_confirmation", data)

    @patch("app._ai_request", side_effect=["hamko batayiye kya karen", "कृपया तुरंत डॉक्टर से संपर्क करें।"])
    def test_chatbot_hindi_enforces_devanagari(self, _mock_ai):
        response = self.client.post(
            "/chatbot",
            json={"message": "दवा की प्रतिक्रिया में क्या करें", "language": "Hindi"}
        )
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertIn("कृपया", data["reply"])

    @patch("app._ai_request", side_effect=["hamko batayiye", "phir se pucho"])
    def test_chatbot_hindi_fallback_on_non_hindi_output(self, _mock_ai):
        response = self.client.post(
            "/chatbot",
            json={"message": "मदद चाहिए", "language": "Hindi"}
        )
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertIn("माफ़ कीजिए", data["reply"])


if __name__ == "__main__":
    unittest.main()
