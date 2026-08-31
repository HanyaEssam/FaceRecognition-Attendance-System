import sys
import types
import unittest
from pathlib import Path

import cv2
import numpy as np


BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

# plate_service uses these symbols only when real OCR inference is requested.
# Keeping them lightweight lets the post-processing rules be tested alone.
ocr_stub = types.ModuleType("ocr_service")
ocr_stub.get_result_payload = lambda result: result
ocr_stub.ocr = object()
ocr_stub.predict_with_ocr = lambda image: []
sys.modules.setdefault("ocr_service", ocr_stub)

import plate_service


class PlatePostProcessingTests(unittest.TestCase):
    def test_normalizes_arabic_digits_and_discards_punctuation(self):
        self.assertEqual(
            plate_service._normalize_plate_fragment("أ ب-١٢٣٤!"),
            "أب1234",
        )

    def test_removes_separator_one_at_letters_digits_boundary(self):
        self.assertEqual(
            plate_service._remove_false_separator_one("أق16729"),
            "أق6729",
        )
        self.assertEqual(
            plate_service._remove_false_separator_one("67291أق"),
            "6729أق",
        )

    def test_keeps_a_real_one_on_valid_plate(self):
        self.assertEqual(
            plate_service._remove_false_separator_one("أق1729"),
            "أق1729",
        )

    def test_does_not_guess_when_one_is_inside_number(self):
        self.assertEqual(
            plate_service._remove_false_separator_one("أق67129"),
            "أق67129",
        )

    def test_colored_header_detection_uses_box_pixels(self):
        image = np.full((100, 200, 3), 245, dtype=np.uint8)
        image[:40, :] = (220, 100, 20)
        self.assertGreater(
            plate_service._colored_background_ratio(
                image, (10, 5, 190, 35)
            ),
            plate_service.HEADER_COLOR_RATIO,
        )

    def test_ocr_selects_registration_row_and_ignores_header(self):
        image = np.full((128, 240, 3), 245, dtype=np.uint8)
        image[:48, :] = (220, 100, 20)
        payload = {
            "rec_texts": ["مصر", "أق", "٦٧٢٩"],
            "rec_scores": [0.99, 0.91, 0.93],
            "rec_boxes": [
                [145, 8, 225, 38],
                [145, 68, 225, 112],
                [15, 68, 125, 112],
            ],
        }
        original_predict = plate_service.predict_with_ocr
        try:
            plate_service.predict_with_ocr = lambda crop: [payload]
            result = plate_service._read_text_once(image)
        finally:
            plate_service.predict_with_ocr = original_predict

        self.assertNotIn("مصر", result["text"])
        self.assertEqual(result["text"].replace(" ", ""), "أق6729")
        self.assertEqual(result["vehicle_type"], "car")
        self.assertLess(
            plate_service._colored_background_ratio(
                image, (10, 55, 190, 90)
            ),
            plate_service.HEADER_COLOR_RATIO,
        )

    def test_keeps_registration_under_saturated_night_lighting(self):
        image = np.full((128, 240, 3), (20, 125, 235), dtype=np.uint8)
        payload = {
            "rec_texts": ["كيج", "٨١٧٥"],
            "rec_scores": [0.89, 0.87],
            "rec_boxes": [[140, 65, 225, 112], [15, 65, 125, 112]],
        }
        original_predict = plate_service.predict_with_ocr
        try:
            plate_service.predict_with_ocr = lambda crop: [payload]
            result = plate_service._read_text_once(image)
        finally:
            plate_service.predict_with_ocr = original_predict

        self.assertEqual(result["text"].replace(" ", ""), "كيج8175")

    def test_combines_stacked_motorcycle_registration_rows(self):
        image = np.full((160, 100, 3), 245, dtype=np.uint8)
        image[:35, :] = (220, 100, 20)
        payload = {
            "rec_texts": ["مصر", "بس", "٩٣٤١"],
            "rec_scores": [0.98, 0.90, 0.92],
            "rec_boxes": [
                [45, 5, 95, 30],
                [20, 48, 80, 78],
                [15, 100, 85, 142],
            ],
        }
        original_predict = plate_service.predict_with_ocr
        try:
            plate_service.predict_with_ocr = lambda crop: [payload]
            result = plate_service._read_text_once(image)
        finally:
            plate_service.predict_with_ocr = original_predict

        self.assertNotIn("مصر", result["text"])
        self.assertEqual(result["text"].replace(" ", ""), "بس9341")
        self.assertEqual(result["vehicle_type"], "motorcycle")

    def test_rotated_portrait_plate_stays_motorcycle_after_ocr_rotation(self):
        image = np.full((180, 100, 3), 245, dtype=np.uint8)
        original_read_once = plate_service._read_text_once

        def fake_read_once(oriented):
            if oriented.shape[1] > oriented.shape[0]:
                return {
                    "text": "بس 9341",
                    "ocr_confidence": 0.94,
                    "quality_score": 1.2,
                    "vehicle_type": "car",
                }
            return {
                "text": "",
                "ocr_confidence": 0.0,
                "quality_score": 0.0,
                "vehicle_type": "unknown",
            }

        try:
            plate_service._read_text_once = fake_read_once
            result = plate_service._read_text(image)
        finally:
            plate_service._read_text_once = original_read_once

        self.assertNotEqual(result["ocr_orientation"], "original")
        self.assertEqual(result["vehicle_type"], "motorcycle")

    def test_classifies_configured_plate_header_colors(self):
        samples = {
            "light_blue": ((255, 170, 50), "ملاكي"),
            "yellow": ((0, 255, 255), "جمرك"),
            "orange": ((0, 140, 255), "أجرة"),
            "red": ((0, 0, 255), "نقل"),
            "grey": ((140, 140, 140), "أتوبيس عام"),
            "dark_blue": ((120, 50, 10), "شرطة"),
            "brown": ((30, 70, 120), "تجارية"),
            "green": ((0, 180, 0), "هيئة دبلوماسية"),
        }
        for expected_color, (bgr, expected_type) in samples.items():
            with self.subTest(color=expected_color):
                image = np.full((100, 200, 3), 245, dtype=np.uint8)
                image[:38, :] = bgr
                result = plate_service._classify_plate_header(image)
                self.assertEqual(result["plate_color"], expected_color)
                self.assertEqual(result["plate_type"], expected_type)
                self.assertGreater(result["plate_type_confidence"], 0.5)

    def test_yellow_header_outranks_shadowed_grey_registration_area(self):
        image = np.full((100, 200, 3), 170, dtype=np.uint8)
        image[:24, :] = (0, 255, 255)

        result = plate_service._classify_plate_header(image)

        self.assertEqual(result["plate_color"], "yellow")
        self.assertEqual(result["plate_type"], "جمرك")


if __name__ == "__main__":
    unittest.main()
