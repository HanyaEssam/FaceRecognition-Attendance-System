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
    def test_character_reader_maps_labels_and_orders_letters_rtl_digits_ltr(self):
        class FakeBox:
            def __init__(self, class_index, confidence, bounds):
                self.cls = np.array([class_index], dtype=np.float32)
                self.conf = np.array([confidence], dtype=np.float32)
                self.xyxy = np.array([bounds], dtype=np.float32)

        class FakeResult:
            names = {0: "1", 1: "2", 2: "3", 3: "4", 4: "baa", 5: "qaaf"}
            boxes = [
                FakeBox(4, 0.96, [170, 40, 190, 85]),
                FakeBox(5, 0.95, [140, 40, 160, 85]),
                FakeBox(0, 0.93, [15, 40, 30, 85]),
                FakeBox(1, 0.94, [40, 40, 55, 85]),
                FakeBox(2, 0.92, [65, 40, 80, 85]),
                FakeBox(3, 0.91, [90, 40, 105, 85]),
            ]

        class FakeReader:
            names = FakeResult.names

            def __call__(self, image, **_kwargs):
                return [FakeResult()]

        original_reader = plate_service._character_reader
        try:
            plate_service._character_reader = FakeReader()
            result = plate_service._read_characters_once(
                np.full((128, 220, 3), 245, dtype=np.uint8)
            )
        finally:
            plate_service._character_reader = original_reader

        self.assertIsNotNone(result)
        self.assertEqual(result["text"], "\u0628\u0642 1234")
        self.assertEqual(result["reading_source"], "character_reader")
        self.assertEqual(plate_service._character_from_label("Thaa"), "\u0638")
        self.assertEqual(
            plate_service._separate_plate_groups("\u0628\u06421234"),
            "\u0628\u0642 1234",
        )

    def test_character_reader_is_used_for_partial_reading_before_ocr(self):
        reader_result = {
            "text": "\u0628\u0642",
            "ocr_confidence": 0.87,
            "quality_score": 0.6,
            "vehicle_type": "unknown",
            "reading_source": "character_reader",
        }
        original_reader = plate_service._read_characters_once
        original_ocr = plate_service._read_text_once
        try:
            plate_service._read_characters_once = lambda crop: reader_result.copy()
            plate_service._read_text_once = lambda crop: self.fail("OCR should not run")
            result = plate_service._read_text(
                np.full((80, 240, 3), 245, dtype=np.uint8)
            )
        finally:
            plate_service._read_characters_once = original_reader
            plate_service._read_text_once = original_ocr

        self.assertEqual(result["text"], "\u0628\u0642")
        self.assertEqual(result["reading_source"], "character_reader")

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

        def fake_read_once(oriented, **_):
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
            # Real taxi headers measured hue 5-14 (BGR ~ (40, 125, 250)).
            "orange": ((40, 125, 250), "أجرة"),
            "red": ((0, 0, 255), "نقل"),
            "grey": ((140, 140, 140), "أتوبيس عام"),
            "dark_blue": ((120, 50, 10), "شرطة"),
            # Real brown headers: a dull tan, hue ~17, saturation 73-100.
            "brown": (hsv_to_bgr(17, 85, 200), "تجارية"),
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


def hsv_to_bgr(hue, saturation, value):
    pixel = np.uint8([[[hue, saturation, value]]])
    return tuple(int(v) for v in cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0])


def plate_with_header(header_bgr, body_bgr=(245, 245, 245)):
    image = np.full((100, 200, 3), body_bgr, dtype=np.uint8)
    image[:32, :] = header_bgr
    # Registration characters, so the white area is not one flat colour.
    for x in range(30, 180, 30):
        image[50:85, x : x + 8] = (20, 20, 20)
    return image


class PlateTypeTests(unittest.TestCase):
    def test_orange_street_light_does_not_turn_white_plate_orange(self):
        # A light-blue plate under a sodium lamp: every colour is multiplied
        # by the lamp colour, so the white looks orange (as in car2.jpeg).
        lamp = np.array([0.57, 0.82, 0.98])
        header = tuple(int(v) for v in np.array([255, 170, 50]) * lamp)
        body = tuple(int(v) for v in np.array([245, 245, 245]) * lamp)

        result = plate_service._classify_plate_header(plate_with_header(header, body))

        self.assertEqual(result["plate_color"], "light_blue")
        self.assertEqual(result["plate_type"], "ملاكي")

    def test_dull_medium_blue_header_is_police(self):
        # Police headers measured: brightness ~150, saturation ~130-150.
        result = plate_service._classify_plate_header(
            plate_with_header(hsv_to_bgr(105, 135, 150))
        )
        self.assertEqual(result["plate_color"], "dark_blue")
        self.assertEqual(result["plate_type"], "شرطة")

    def test_dark_but_strongly_coloured_header_is_private_at_night(self):
        # Night-time private headers: dark (~140) but very saturated (~200+).
        result = plate_service._classify_plate_header(
            plate_with_header(hsv_to_bgr(110, 230, 140))
        )
        self.assertEqual(result["plate_color"], "light_blue")

    def test_plate_without_coloured_header_is_unknown(self):
        result = plate_service._classify_plate_header(
            plate_with_header((245, 245, 245))
        )
        self.assertEqual(result["plate_color"], "unknown")
        self.assertEqual(result["plate_type"], "غير معروف")

    def test_bottom_coloured_area_is_ignored_when_orientation_is_known(self):
        # A white plate on an orange car: the colour below the plate must not
        # be taken for the header (the old four-side search did exactly that).
        image = plate_with_header((60, 150, 240))
        image[:32, :] = (235, 235, 235)
        image[88:, :] = (0, 140, 255)
        self.assertEqual(
            plate_service._classify_plate_header(image)["plate_color"], "unknown"
        )

    def test_amber_customs_yellow_is_not_orange(self):
        # Real customs headers measured hue 17-24; taxi orange 5-14.
        yellow = plate_service._classify_plate_header(
            plate_with_header(hsv_to_bgr(21, 210, 245))
        )
        orange = plate_service._classify_plate_header(
            plate_with_header(hsv_to_bgr(10, 170, 245))
        )
        self.assertEqual(yellow["plate_type"], "جمرك")
        self.assertEqual(orange["plate_type"], "أجرة")

    def test_dull_tan_header_is_brown_not_yellow(self):
        # Same hue as customs yellow, but far less colourful.
        brown = plate_service._classify_plate_header(
            plate_with_header(hsv_to_bgr(17, 90, 210))
        )
        self.assertEqual(brown["plate_type"], "تجارية")

    def test_latin_transliteration_row_is_not_counted(self):
        image = np.full((200, 360, 3), 245, dtype=np.uint8)
        payload = {
            "rec_texts": ["٦٤٨", "أ ه ج", "6 4 8", "GHA"],
            "rec_scores": [0.93, 0.77, 0.82, 0.96],
            "rec_boxes": [
                [20, 40, 170, 120], [190, 40, 340, 120],
                [40, 120, 150, 150], [210, 120, 320, 150],
            ],
        }
        original_predict = plate_service.predict_with_ocr
        try:
            plate_service.predict_with_ocr = lambda crop: [payload]
            result = plate_service._read_text_once(image)
        finally:
            plate_service.predict_with_ocr = original_predict

        self.assertEqual(result["text"].replace(" ", ""), "أهج648")

    def test_wrong_ocr_orientation_falls_back_to_upright(self):
        # A real diplomatic plate (digits only) was "read" upside down as
        # garbage that looked valid; that guess must not hide the header.
        plate = plate_with_header(hsv_to_bgr(74, 195, 200))
        result = plate_service._classify_plate_type(
            plate, {"text": "أ51ذ13", "ocr_orientation": "upside_down"}
        )
        self.assertEqual(result["plate_type"], "هيئة دبلوماسية")

    def test_trusted_ocr_orientation_is_used(self):
        # A side-mounted plate OCR read after turning it clockwise.
        upright = plate_with_header((0, 0, 255))
        sideways = cv2.rotate(upright, cv2.ROTATE_90_COUNTERCLOCKWISE)
        result = plate_service._classify_plate_type(
            sideways, {"text": "عبع 4871", "ocr_orientation": "clockwise"}
        )
        self.assertEqual(result["plate_color"], "red")

    def test_plate_is_turned_the_way_ocr_read_it(self):
        image = np.zeros((10, 20, 3), dtype=np.uint8)
        image[0, 0] = 255
        ccw = plate_service._orient_plate(image, "deskewed+counterclockwise")
        cw = plate_service._orient_plate(image, "clockwise")
        flipped = plate_service._orient_plate(image, "upside_down")

        self.assertEqual(ccw.shape[:2], (20, 10))
        self.assertEqual(ccw[19, 0, 0], 255)
        self.assertEqual(cw[0, 9, 0], 255)
        self.assertEqual(flipped[9, 19, 0], 255)
        self.assertIs(plate_service._orient_plate(image, "deskewed"), image)


def rotated_rect(center, width, height, angle):
    """Corners of a rotated rectangle in PaddleOCR order (tl, tr, br, bl)."""
    theta = np.radians(angle)
    direction = np.array([np.cos(theta), np.sin(theta)])
    normal = np.array([-np.sin(theta), np.cos(theta)])
    c = np.asarray(center, dtype=np.float64)
    half_w, half_h = direction * width / 2, normal * height / 2
    return np.array(
        [c - half_w - half_h, c + half_w - half_h,
         c + half_w + half_h, c - half_w + half_h],
        dtype=np.float32,
    )


def bounds_of(polygon):
    return [*polygon.min(axis=0).tolist(), *polygon.max(axis=0).tolist()]


def fake_reading(text="", quality=0.0, angle=0.0, vehicle_type="unknown"):
    return {
        "text": text,
        "ocr_confidence": quality,
        "quality_score": quality,
        "vehicle_type": vehicle_type,
        "text_angle": angle,
    }


class TiltedPlateTests(unittest.TestCase):
    def setUp(self):
        # These tests script each OCR pass; keep the enlargement retry out.
        self._retry_heights = plate_service.UPSCALE_RETRY_HEIGHTS
        plate_service.UPSCALE_RETRY_HEIGHTS = ()

    def tearDown(self):
        plate_service.UPSCALE_RETRY_HEIGHTS = self._retry_heights

    def test_estimates_tilt_from_text_polygons(self):
        polygons = [
            rotated_rect((100, 60), 80, 25, 15),
            rotated_rect((40, 50), 60, 25, 13),
            # A near-square single character must not influence the estimate.
            rotated_rect((160, 70), 22, 25, -30),
        ]
        self.assertAlmostEqual(
            plate_service._estimate_text_angle(polygons), 15, delta=2.5
        )
        self.assertEqual(plate_service._estimate_text_angle([]), 0.0)

    def test_rotating_by_estimated_angle_levels_the_text(self):
        image = np.zeros((200, 260, 3), dtype=np.uint8)
        polygon = rotated_rect((130, 100), 180, 12, 20)
        cv2.fillPoly(image, [np.round(polygon).astype(np.int32)], (255, 255, 255))
        angle = plate_service._estimate_text_angle([polygon])

        rotated, _ = plate_service._rotate_keep_all(image, angle)

        ys, xs = np.nonzero(rotated[:, :, 0] > 127)
        slope = np.polyfit(xs, ys, 1)[0]
        self.assertLess(abs(np.degrees(np.arctan(slope))), 1.5)

    def test_recovers_true_plate_size_from_tilted_bounding_box(self):
        polygon = rotated_rect((0, 0), 200, 60, 25)
        x1, y1, x2, y2 = bounds_of(polygon)
        width, height = plate_service._unrotated_size(x2 - x1, y2 - y1, 25)
        self.assertAlmostEqual(width, 200, delta=1)
        self.assertAlmostEqual(height, 60, delta=1)
        # Too close to 45 degrees to solve reliably.
        self.assertIsNone(plate_service._unrotated_size(150, 150, 44))

    def test_tilted_row_is_read_as_one_car_registration(self):
        # Letters on the right, digits on the left, on a row sloping 15
        # degrees: their centres differ by ~32 px vertically, beyond the
        # level-row tolerance, so y-based grouping would split the row.
        image = np.full((160, 260, 3), 245, dtype=np.uint8)
        letters = rotated_rect((190, 90), 70, 30, 15)
        digits = rotated_rect((70, 58), 100, 30, 15)
        payload = {
            "rec_texts": ["أق", "٦٧٢٩"],
            "rec_scores": [0.91, 0.93],
            "rec_boxes": [bounds_of(letters), bounds_of(digits)],
            "rec_polys": [letters.tolist(), digits.tolist()],
        }
        original_predict = plate_service.predict_with_ocr
        try:
            plate_service.predict_with_ocr = lambda crop: [payload]
            result = plate_service._read_text_once(image)
        finally:
            plate_service.predict_with_ocr = original_predict

        self.assertEqual(result["text"].replace(" ", ""), "أق6729")
        self.assertEqual(result["vehicle_type"], "car")
        self.assertAlmostEqual(result["text_angle"], 15, delta=0.5)

    def test_header_check_uses_polygon_not_its_bounding_box(self):
        image = np.full((140, 220, 3), (220, 100, 20), dtype=np.uint8)
        strip = rotated_rect((110, 70), 200, 16, -25)
        cv2.fillPoly(image, [np.round(strip).astype(np.int32)], (245, 245, 245))

        box_ratio = plate_service._colored_background_ratio(
            image, tuple(bounds_of(strip))
        )
        polygon_ratio = plate_service._colored_background_ratio(
            image, tuple(bounds_of(strip)), strip
        )

        self.assertGreater(box_ratio, plate_service.HEADER_COLOR_RATIO)
        self.assertLess(polygon_ratio, 0.1)

    def test_tilted_plate_is_deskewed_and_reread(self):
        crop = np.full((120, 220, 3), 245, dtype=np.uint8)
        calls = []

        def fake_read_once(oriented, **_):
            calls.append(oriented.shape)
            if len(calls) == 1:
                return fake_reading("أق 67", 0.6, angle=15.0)
            return fake_reading("أق 6729", 1.1, vehicle_type="car")

        original_read_once = plate_service._read_text_once
        try:
            plate_service._read_text_once = fake_read_once
            result = plate_service._read_text(crop)
        finally:
            plate_service._read_text_once = original_read_once

        self.assertEqual(result["ocr_orientation"], "deskewed")
        self.assertEqual(result["text"], "أق 6729")
        self.assertEqual(result["tilt_angle"], 15.0)
        # The second pass ran on the straightened, re-cropped image: the true
        # plate is wider and flatter than its tilted bounding box.
        self.assertGreater(calls[1][1] / calls[1][0], crop.shape[1] / crop.shape[0])

    def test_refines_tilt_when_straightened_text_is_still_tilted(self):
        crop = np.full((120, 220, 3), 245, dtype=np.uint8)
        readings = iter([
            fake_reading("ق7", 0.5, angle=-14.0),      # first, estimate off
            fake_reading("رق7", 0.7, angle=2.5),       # deskewed, still tilted
            fake_reading("رق 6729", 1.1, angle=0.0, vehicle_type="car"),
        ])

        original_read_once = plate_service._read_text_once
        try:
            plate_service._read_text_once = lambda oriented, **_: next(readings)
            result = plate_service._read_text(crop)
        finally:
            plate_service._read_text_once = original_read_once

        self.assertEqual(result["text"], "رق 6729")
        self.assertEqual(result["tilt_angle"], -11.5)
        self.assertEqual(result["ocr_orientation"], "deskewed")

    def test_level_plate_skips_deskew_pass(self):
        crop = np.full((60, 200, 3), 245, dtype=np.uint8)
        calls = []

        def fake_read_once(oriented, **_):
            calls.append(oriented.shape)
            return fake_reading("أق 6729", 1.1, angle=1.5, vehicle_type="car")

        original_read_once = plate_service._read_text_once
        try:
            plate_service._read_text_once = fake_read_once
            result = plate_service._read_text(crop)
        finally:
            plate_service._read_text_once = original_read_once

        self.assertEqual(len(calls), 1)
        self.assertEqual(result["ocr_orientation"], "original")
        self.assertEqual(result["tilt_angle"], 0.0)

    def test_strongly_tilted_car_plate_is_not_called_motorcycle(self):
        # A 200x60 car plate tilted 38 degrees has a near-square bounding box.
        polygon = rotated_rect((0, 0), 200, 60, 38)
        x1, y1, x2, y2 = bounds_of(polygon)
        self.assertTrue(plate_service._is_portrait_like((x2 - x1, y2 - y1)))
        crop = np.full((round(y2 - y1), round(x2 - x1), 3), 245, dtype=np.uint8)
        calls = []

        def fake_read_once(oriented, **_):
            calls.append(oriented.shape)
            if len(calls) == 1:
                return fake_reading("", 0.0, angle=38.0)
            return fake_reading("أق 6729", 1.1, vehicle_type="car")

        original_read_once = plate_service._read_text_once
        try:
            plate_service._read_text_once = fake_read_once
            result = plate_service._read_text(crop)
        finally:
            plate_service._read_text_once = original_read_once

        self.assertEqual(result["vehicle_type"], "car")
        # The straightened plate is landscape, so no 90-degree trials ran.
        self.assertEqual(len(calls), 2)

    def test_upside_down_reading_used_only_when_clearly_better(self):
        crop = np.full((60, 200, 3), 245, dtype=np.uint8)
        crop[:10, :10] = 0  # marks the top-left corner

        def make_fake(flipped_quality):
            def fake_read_once(oriented, **_):
                if oriented[-1, -1, 0] == 0:  # corner moved: rotated 180
                    return fake_reading("بس 9341", flipped_quality, vehicle_type="car")
                return fake_reading("س 93", 0.5)
            return fake_read_once

        original_read_once = plate_service._read_text_once
        try:
            plate_service._read_text_once = make_fake(1.1)
            flipped = plate_service._read_text(crop)
            plate_service._read_text_once = make_fake(0.55)
            upright = plate_service._read_text(crop)
        finally:
            plate_service._read_text_once = original_read_once

        self.assertEqual(flipped["ocr_orientation"], "upside_down")
        self.assertEqual(flipped["text"], "بس 9341")
        self.assertEqual(upright["ocr_orientation"], "original")

    def test_colour_is_read_from_straightened_plate_not_background(self):
        # A white plate with a light-blue header, tilted 20 degrees on a
        # green car body. The axis-aligned crop's corners are green.
        image = np.full((260, 320, 3), (0, 160, 0), dtype=np.uint8)
        plate = rotated_rect((160, 130), 220, 90, 20)
        header = rotated_rect(
            (160 + 32 * np.sin(np.radians(20)), 130 - 32 * np.cos(np.radians(20))),
            220, 26, 20,
        )
        cv2.fillPoly(image, [np.round(plate).astype(np.int32)], (245, 245, 245))
        cv2.fillPoly(image, [np.round(header).astype(np.int32)], (255, 170, 50))
        x1, y1, x2, y2 = (round(v) for v in bounds_of(plate))
        pad = 15
        padded = image[y1 - pad:y2 + pad, x1 - pad:x2 + pad]
        plate_box = (pad, pad, pad + x2 - x1, pad + y2 - y1)

        straightened = plate_service._straightened_plate(padded, plate_box, 20.0)
        result = plate_service._classify_plate_header(straightened)

        self.assertEqual(result["plate_color"], "light_blue")
        self.assertAlmostEqual(straightened.shape[1], 220, delta=6)
        self.assertAlmostEqual(straightened.shape[0], 90, delta=6)


def draw_digit_shapes(kinds):
    """Draw simplified Arabic digits: 'bar' (tall digit), 'ring' (٥), 'dot' (٠)."""
    image = np.full((70, 60 * len(kinds) + 20, 3), 245, dtype=np.uint8)
    for index, kind in enumerate(kinds):
        x = 30 + index * 60
        if kind == "bar":
            cv2.rectangle(image, (x, 15), (x + 8, 55), (0, 0, 0), -1)
        elif kind == "ring":
            cv2.circle(image, (x + 4, 42), 12, (0, 0, 0), 4)
        else:
            cv2.circle(image, (x + 4, 42), 6, (0, 0, 0), -1)
    return image


class ZeroFiveRepairTests(unittest.TestCase):
    def repair(self, kinds, text):
        image = draw_digit_shapes(kinds)
        bounds = (0, 0, image.shape[1], image.shape[0])
        return plate_service._repair_five_read_as_zero(image, bounds, text)

    def test_zero_on_a_ring_becomes_five(self):
        self.assertEqual(self.repair(["bar", "ring", "bar"], "806"), "856")

    def test_real_zero_dots_are_kept(self):
        self.assertEqual(self.repair(["bar", "dot", "dot", "ring"], "2005"), "2005")
        self.assertEqual(self.repair(["bar", "dot", "ring"], "105"), "105")

    def test_only_the_misread_zero_changes(self):
        self.assertEqual(self.repair(["bar", "ring", "dot", "ring"], "3005"), "3505")

    def test_specks_of_dirt_are_not_mistaken_for_zero_dots(self):
        # Night-time grain: small blobs above and below the digit row.
        image = draw_digit_shapes(["bar", "ring", "bar"])
        for x, y in ((20, 6), (75, 62), (95, 60), (140, 5)):
            cv2.circle(image, (x, y), 3, (0, 0, 0), -1)
        bounds = (0, 0, image.shape[1], image.shape[0])
        self.assertEqual(
            plate_service._repair_five_read_as_zero(image, bounds, "806"), "856"
        )

    def test_text_without_zero_is_untouched(self):
        self.assertEqual(self.repair(["bar", "ring"], "15"), "15")

    def test_full_ocr_pass_repairs_the_digit_box(self):
        image = draw_digit_shapes(["bar", "ring", "bar"])
        payload = {
            "rec_texts": ["٨٠٦"],
            "rec_scores": [0.9],
            "rec_boxes": [[0, 0, image.shape[1], image.shape[0]]],
        }
        original_predict = plate_service.predict_with_ocr
        try:
            plate_service.predict_with_ocr = lambda crop: [payload]
            result = plate_service._read_text_once(image)
        finally:
            plate_service.predict_with_ocr = original_predict
        self.assertEqual(result["text"], "856")


class SmallPlateUpscaleTests(unittest.TestCase):
    def test_weak_small_plate_is_reread_larger_and_size_is_kept(self):
        crop = np.full((110, 90, 3), 245, dtype=np.uint8)
        heights = []

        def fake_read_once(oriented, min_height=plate_service.MIN_OCR_HEIGHT):
            heights.append(min_height)
            if min_height == 384:
                return fake_reading("عبع 4871", 1.1, vehicle_type="motorcycle")
            return fake_reading("187", 0.4)

        original_read_once = plate_service._read_text_once
        try:
            plate_service._read_text_once = fake_read_once
            result = plate_service._read_text(crop)
        finally:
            plate_service._read_text_once = original_read_once

        self.assertEqual(result["text"], "عبع 4871")
        self.assertEqual(result["vehicle_type"], "motorcycle")
        self.assertEqual(heights[:2], [plate_service.MIN_OCR_HEIGHT, 384])
        # The 90-degree trials for this portrait plate reuse the chosen size.
        self.assertTrue(all(height == 384 for height in heights[2:]))

    def test_good_reading_is_not_reread(self):
        crop = np.full((60, 200, 3), 245, dtype=np.uint8)
        heights = []

        def fake_read_once(oriented, min_height=plate_service.MIN_OCR_HEIGHT):
            heights.append(min_height)
            return fake_reading("أق 6729", 1.1, vehicle_type="car")

        original_read_once = plate_service._read_text_once
        try:
            plate_service._read_text_once = fake_read_once
            plate_service._read_text(crop)
        finally:
            plate_service._read_text_once = original_read_once

        self.assertEqual(heights, [plate_service.MIN_OCR_HEIGHT])


class DetectCropTests(unittest.TestCase):
    def test_ocr_crop_is_padded_and_plate_box_locates_the_plate(self):
        class FakeTensor:
            def __init__(self, values):
                self.values = values

            def __getitem__(self, index):
                return self

            def tolist(self):
                return self.values

            def __float__(self):
                return float(self.values)

        class FakeBox:
            xyxy = FakeTensor([100.0, 80.0, 300.0, 140.0])
            conf = FakeTensor(0.9)

        class FakeResult:
            boxes = [FakeBox()]

        image = np.full((400, 500, 3), 200, dtype=np.uint8)
        ok, encoded = cv2.imencode(".jpg", image)
        self.assertTrue(ok)
        seen = {}

        def fake_read_text(crop, plate_box=None):
            seen["crop"] = crop.shape
            seen["plate_box"] = plate_box
            return {"text": "أق 6729", "ocr_confidence": 0.9, "tilt_angle": 0.0}

        original = plate_service._detector, plate_service._read_text
        try:
            plate_service._detector = lambda img, verbose=False: [FakeResult()]
            plate_service._read_text = fake_read_text
            result = plate_service.detect(encoded.tobytes())
        finally:
            plate_service._detector, plate_service._read_text = original

        # 200x60 box padded by 24 px / 7 px per side (12%) -> 248x74.
        self.assertEqual(seen["crop"][:2], (74, 248))
        self.assertEqual(seen["plate_box"], (24, 7, 224, 67))
        self.assertEqual(result["plates"][0]["bbox"], [100, 80, 300, 140])


if __name__ == "__main__":
    unittest.main()
