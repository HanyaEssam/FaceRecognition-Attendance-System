"""License-plate detection and OCR used by the attendance API."""

import base64
import logging
import re
import time
from pathlib import Path
from threading import Lock
from typing import Any

import cv2
import numpy as np

from ocr_service import get_result_payload, ocr as shared_ocr, predict_with_ocr
from text_utils import normalize_digits


logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
PLATE_MODEL_PATH = MODELS_DIR / "plate_detector.pt"
PLATE_CHARACTER_READER_MODEL_PATH = MODELS_DIR / "plate_character_reader.pt"
MAX_IMAGE_DIMENSION = 1920
MIN_OCR_HEIGHT = 128
# Larger enlargements tried, in order, when the default-size reading is weak.
# Two-row motorcycle plates measured ~90x110 px in real photos only read
# correctly at 384.
UPSCALE_RETRY_HEIGHTS = (384, 256)
ROTATION_TRIAL_MIN_HEIGHT_RATIO = 0.85
HEADER_COLOR_MIN_SATURATION = 65
HEADER_COLOR_MIN_VALUE = 45
HEADER_COLOR_RATIO = 0.32

# ---- Plate type (header colour) --------------------------------------------
# Thresholds below were measured on the labelled photos in
# tests/plate_samples (13 plates: light blue, dark blue, orange, red).
#
# The registration area of every Egyptian plate is white, so its colour in the
# photo is the colour of the light. Dividing it out removes e.g. the orange
# cast of sodium street lamps; the gains are limited so a dirty plate cannot
# produce extreme colours. Brightness is then scaled so the white reads 230,
# which makes the header's brightness comparable between day and night.
WHITE_BALANCE_GAIN_LIMITS = (0.6, 2.5)
WHITE_TARGET_VALUE = 230.0
WHITE_SCALE_LIMITS = (0.5, 4.0)
# A header row is one where at least this share of pixels is clearly coloured.
HEADER_MIN_SATURATION = 70
HEADER_MIN_VALUE = 35
HEADER_ROW_MIN_COLOURED = 0.35
# The header sits in the top part of an upright plate (measured 27-43% tall).
HEADER_SEARCH_RATIO = 0.55
MIN_HEADER_BAND_RATIO = 0.08
# Light vs dark blue (ملاكي vs شرطة). After normalisation, police headers
# measured brightness 97-152 with saturation 124-150; private headers
# brightness 143-252, and the darkest private one (night) saturation 197.
# Dark blue: brightness below 130, or below 165 while not strongly coloured.
DARK_BLUE_MAX_VALUE = 130
DARK_BLUE_SOFT_MAX_VALUE = 165
DARK_BLUE_SOFT_MAX_SATURATION = 160
# Brown (تجارية) headers are a dull tan: the same hue as customs yellow
# (16-18) but far less colourful. Measured saturation: brown 73-100, orange
# 150-167, customs yellow 205-213.
BROWN_MAX_SATURATION = 130
# A grey (bus) header is a low-saturation band clearly darker than the white.
GREY_MAX_SATURATION = 50
GREY_VALUE_RATIO_RANGE = (0.30, 0.85)
GREY_MIN_BAND_RATIO = 0.12
# Below this confidence the type is reported as unknown instead of guessed.
MIN_PLATE_TYPE_CONFIDENCE = 0.45
MIN_PLATE_LETTERS = 2
MAX_PLATE_LETTERS = 3
MIN_PLATE_DIGITS = 3
MAX_PLATE_DIGITS = 4
# Detector boxes are axis-aligned and tight; a tilted plate's corner characters
# fall outside them. Pad each side by this fraction of the box size before OCR.
CROP_PADDING_RATIO = 0.12
# Straighten the crop when the estimated text tilt lies in this range (degrees).
# Larger tilts are handled by the 90-degree orientation candidates instead.
MIN_DESKEW_ANGLE = 4.0
MAX_DESKEW_ANGLE = 45.0
# The first estimate can be a few degrees off when OCR merges a whole row into
# one box. If the straightened reading is still weak and its text is still
# tilted by at least this much, refine the angle once.
MIN_REFINE_ANGLE = 1.0
# A text box must be at least this much longer than tall to contribute to the
# tilt estimate; near-square boxes (single characters) give unreliable angles.
MIN_ANGLE_BOX_ASPECT = 1.2
# Below this quality the reading is weak enough to also try the crop upside
# down. A valid plate shape read with ~0.8 OCR confidence scores about 1.07.
GOOD_READING_QUALITY = 0.95
# An upside-down reading must beat the upright one by this margin, because
# some Arabic digits (e.g. ٧/٨) turn into each other when rotated 180 degrees.
UPSIDE_DOWN_MARGIN = 0.10
# Arabic zero (٠) is a small dot; five (٥) is a large ring. OCR sometimes
# reads ٥ as ٠. A shape whose larger side is under this fraction of the
# tallest digit's height is a zero dot; anything bigger is treated as a five.
# Measured: zero dots are 0.36-0.45 of the tallest digit, fives 0.62-0.81.
ZERO_DOT_MAX_SIZE_RATIO = 0.5
# Blobs smaller than this fraction of the tallest digit are noise, not zeros.
ZERO_DOT_MIN_SIZE_RATIO = 0.2
# A character crop is much smaller than the full vehicle image used by the
# plate detector.  Keep this permissive, then let row ordering and confidence
# choose the final reading rather than dropping genuine small characters.
CHARACTER_READER_CONFIDENCE = 0.10

_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064a\u0671-\u06d3]")
_DIGIT_RE = re.compile(r"[0-9]")
_PLATE_CHARACTER_RE = re.compile(r"[\u0621-\u064a\u0671-\u06d30-9]")
_ARABIC_INDIC_DIGIT_RE = re.compile(r"[\u0660-\u0669\u06f0-\u06f9]")
_ARABIC_SCRIPT_RE = re.compile(r"[\u0600-\u06ff]")
_LATIN_RE = re.compile(r"[A-Za-z0-9]")


def _is_latin_only(text: str) -> bool:
    """True for OCR text written in Latin letters/digits with no Arabic."""
    return bool(_LATIN_RE.search(text)) and not _ARABIC_SCRIPT_RE.search(text)


_PLATE_COLOR_TYPES = {
    "light_blue": "ملاكي",
    "yellow": "جمرك",
    "orange": "أجرة",
    "red": "نقل",
    "grey": "أتوبيس عام",
    "dark_blue": "شرطة",
    "brown": "تجارية",
    "green": "هيئة دبلوماسية",
}
_UNKNOWN_PLATE_TYPE = "غير معروف"
# Class names in the character-reader training dataset are transliterated.
# Keeping this conversion here makes the rest of the plate pipeline use the
# same Arabic characters regardless of whether the reader or OCR produced it.
_CHARACTER_LABELS = {
    "7aa": "ح", "taa": "ط", "thaa": "ث", "thaa2": "ظ", "thaa'": "ظ",
    "Taa": "ط", "Thaa": "ظ", "ain": "ع", "alif": "ا", "baa": "ب",
    "daad": "ض", "daal": "د", "faa": "ف", "ghayn": "غ", "haa": "ه",
    "jeem": "ج", "kaaf": "ك", "khaa": "خ", "laam": "ل", "meem": "م",
    "noon": "ن", "qaaf": "ق", "raa": "ر", "saad": "ص", "seen": "س",
    "sheen": "ش", "waw": "و", "yaa": "ي", "zaal": "ذ", "zay": "ز",
}
_load_lock = Lock()
_detector_inference_lock = Lock()
_character_reader_inference_lock = Lock()
_detector = None
_character_reader = None
_startup_error = None
_initialized = False


def initialize() -> bool:
    """Load the process-wide plate detector and character reader at startup."""
    global _detector, _character_reader, _initialized, _startup_error

    if _initialized:
        return _detector is not None

    with _load_lock:
        if _initialized:
            return _detector is not None

        logger.info("========== LICENSE PLATE SERVICE ==========")
        logger.info(f"Plate model path: {PLATE_MODEL_PATH}")
        logger.info(f"Plate model exists: {PLATE_MODEL_PATH.exists()}")
        logger.info(f"Character reader path: {PLATE_CHARACTER_READER_MODEL_PATH}")
        logger.info(
            f"Character reader exists: {PLATE_CHARACTER_READER_MODEL_PATH.exists()}"
        )

        try:
            if not PLATE_MODEL_PATH.exists():
                _startup_error = "License plate detection model is not available."
                logger.warning(f"{_startup_error}")
                return False

            logger.info("Loading YOLO...")
            from ultralytics import YOLO

            _detector = YOLO(str(PLATE_MODEL_PATH))
            logger.info("YOLO ready")

            # The character reader is optional so deployments that have only
            # the detector keep working with the established OCR fallback.
            if PLATE_CHARACTER_READER_MODEL_PATH.exists():
                logger.info("Loading plate character reader...")
                _character_reader = YOLO(str(PLATE_CHARACTER_READER_MODEL_PATH))
                logger.info("Plate character reader ready")
            else:
                logger.warning("character reader unavailable; using PaddleOCR")

            # ocr_service owns the one process-wide Arabic PaddleOCR instance.
            # Plate and national-ID requests share that predictor and its lock.
            logger.info("Reusing process-wide PaddleOCR...")
            if shared_ocr is None:
                raise RuntimeError("PaddleOCR is not available.")
            logger.info("PaddleOCR ready")
            _startup_error = None
            return True
        except Exception as error:
            _detector = None
            _character_reader = None
            _startup_error = repr(error)
            logger.exception("Could not initialize the license plate service")
            return False
        finally:
            _initialized = True
            logger.info("===========================================")


def status() -> dict[str, Any]:
    return {
        "model_found": PLATE_MODEL_PATH.exists(),
        "model_path": str(PLATE_MODEL_PATH),
        "detector_loaded": _detector is not None,
        "character_reader_found": PLATE_CHARACTER_READER_MODEL_PATH.exists(),
        "character_reader_path": str(PLATE_CHARACTER_READER_MODEL_PATH),
        "character_reader_loaded": _character_reader is not None,
        "ocr_loaded": shared_ocr is not None,
        "initialized": _initialized,
    }


def _normalize_plate_fragment(text: str) -> str:
    """Keep Arabic plate letters and normalize Arabic/Persian digits."""
    normalized = normalize_digits(text)
    return "".join(_PLATE_CHARACTER_RE.findall(normalized))


def _character_from_label(label: Any) -> str:
    """Convert a character-reader class label to an Arabic plate character."""
    value = str(label).strip()
    if value in _CHARACTER_LABELS:
        return _CHARACTER_LABELS[value]
    return _normalize_plate_fragment(value)


def _repair_five_read_as_zero(
    image: np.ndarray,
    bounds: tuple[float, float, float, float],
    text: str,
) -> str:
    """Turn a `0` back into `5` when the glyph on the image is not a dot.

    The Arabic recogniser sometimes outputs ٠ (zero, a small dot) for ٥ (five,
    a ring as tall as half a digit). Arabic digits have no dots, so inside a
    digit region each small blob is a real zero and each large one a digit.
    """
    if "0" not in text:
        return text

    height, width = image.shape[:2]
    x1, y1, x2, y2 = bounds
    left = min(max(int(np.floor(x1)), 0), width)
    top = min(max(int(np.floor(y1)), 0), height)
    right = min(max(int(np.ceil(x2)), 0), width)
    bottom = min(max(int(np.ceil(y2)), 0), height)
    region = image[top:bottom, left:right]
    if region.size == 0:
        return text

    digit_count = sum(character.isdigit() for character in text)
    letter_count = sum(_is_arabic_letter(character) for character in text)
    if letter_count:
        # Letters (which do have dots) are on the right of an Egyptian plate
        # and digits on the left; keep only the digits' share of the box.
        share = digit_count / max(1, digit_count + letter_count)
        region = region[:, : max(1, round(region.shape[1] * share))]

    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    min_area = max(4, region.shape[0] * region.shape[1] * 0.002)
    shapes = [
        stat for stat in stats[1:count]
        if stat[cv2.CC_STAT_AREA] >= min_area
        # Ignore the plate frame or divider lines spanning the whole box.
        and stat[cv2.CC_STAT_WIDTH] < region.shape[1] * 0.9
    ]
    if not shapes:
        return text

    def size(stat) -> int:
        return max(stat[cv2.CC_STAT_WIDTH], stat[cv2.CC_STAT_HEIGHT])

    tallest = max(stat[cv2.CC_STAT_HEIGHT] for stat in shapes)
    digits_shapes = [s for s in shapes if size(s) >= tallest * ZERO_DOT_MAX_SIZE_RATIO]
    band_top = min(s[cv2.CC_STAT_TOP] for s in digits_shapes)
    band_bottom = max(
        s[cv2.CC_STAT_TOP] + s[cv2.CC_STAT_HEIGHT] for s in digits_shapes
    )
    band_height = band_bottom - band_top

    # A zero dot is a real blob sitting inside the digit row. Dirt, grain and
    # bolt holes on a worn or night-lit plate are smaller or sit at its edges.
    def is_zero_dot(stat) -> bool:
        center_y = stat[cv2.CC_STAT_TOP] + stat[cv2.CC_STAT_HEIGHT] / 2
        return (
            tallest * ZERO_DOT_MIN_SIZE_RATIO <= size(stat)
            < tallest * ZERO_DOT_MAX_SIZE_RATIO
            and band_top + band_height * 0.15
            <= center_y
            <= band_bottom - band_height * 0.15
        )

    kept = digits_shapes + [s for s in shapes if is_zero_dot(s)]
    is_dot = [
        size(stat) < tallest * ZERO_DOT_MAX_SIZE_RATIO
        for stat in sorted(kept, key=lambda stat: stat[cv2.CC_STAT_LEFT])
    ]

    digits_in_order = [index for index, ch in enumerate(text) if ch.isdigit()]
    characters = list(text)
    if not letter_count and len(is_dot) == digit_count:
        # One shape per digit: digits are written left to right, so match
        # them by position and fix only zeros sitting on a large shape.
        for index, dot in zip(digits_in_order, is_dot):
            if characters[index] == "0" and not dot:
                characters[index] = "5"
    elif not any(is_dot):
        # No dot anywhere, so none of the zeros can be real.
        characters = ["5" if ch == "0" else ch for ch in characters]
    return "".join(characters)


def _colored_background_ratio(
    image: np.ndarray,
    bounds: tuple[float, float, float, float],
    polygon: np.ndarray | None = None,
) -> float:
    """Estimate whether an OCR box lies on a colored plate header.

    When the OCR polygon is known, only pixels inside it are measured. On a
    tilted plate the axis-aligned box of registration text overlaps the
    colored header band and would otherwise be mistaken for header text.
    """
    height, width = image.shape[:2]
    if polygon is not None:
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(mask, [np.round(polygon).astype(np.int32)], 1)
        selected = mask.astype(bool)
        if selected.any():
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            colored = (
                (hsv[:, :, 1] >= HEADER_COLOR_MIN_SATURATION)
                & (hsv[:, :, 2] >= HEADER_COLOR_MIN_VALUE)
            )
            return float(np.mean(colored[selected]))

    x1, y1, x2, y2 = bounds
    left = min(max(int(np.floor(x1)), 0), width)
    top = min(max(int(np.floor(y1)), 0), height)
    right = min(max(int(np.ceil(x2)), 0), width)
    bottom = min(max(int(np.ceil(y2)), 0), height)
    region = image[top:bottom, left:right]
    if region.size == 0:
        return 0.0

    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    colored = (
        (hsv[:, :, 1] >= HEADER_COLOR_MIN_SATURATION)
        & (hsv[:, :, 2] >= HEADER_COLOR_MIN_VALUE)
    )
    return float(np.mean(colored))


def _white_balance(plate: np.ndarray) -> np.ndarray:
    """Remove the light's colour cast using the plate's white registration area.

    `plate` must be upright: the white area is taken from its lower half,
    using the brighter pixels so the black characters are ignored.
    """
    height, width = plate.shape[:2]
    margin = width // 10
    body = plate[height // 2 :, margin : max(margin + 1, width - margin)]
    body = body.reshape(-1, 3).astype(np.float32)
    if body.size == 0:
        return plate.copy()

    luminance = body.sum(axis=1)
    paper = body[luminance >= np.percentile(luminance, 60)]
    white = np.median(paper, axis=0)
    gains = np.clip(
        white.mean() / np.maximum(white, 1.0), *WHITE_BALANCE_GAIN_LIMITS
    )
    scale = np.clip(
        WHITE_TARGET_VALUE / max(float((white * gains).mean()), 1.0),
        *WHITE_SCALE_LIMITS,
    )
    balanced = plate.astype(np.float32) * gains * scale
    return np.clip(balanced, 0, 255).astype(np.uint8)


def _longest_run(flags: np.ndarray) -> tuple[int, int] | None:
    """Return (start, end) of the longest run of True values, or None."""
    best = None
    start = None
    for index, flag in enumerate(list(flags) + [False]):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            if best is None or index - start > best[1] - best[0]:
                best = (start, index)
            start = None
    return best


def _hue_family(hue: np.ndarray) -> np.ndarray:
    """Map OpenCV hues (0-179) to header colour families.

    Measured on real headers: red 178-1, orange (أجرة) 5-14, customs yellow
    (جمرك, an amber yellow) 17-24, green 71-75, blue 98-116.
    """
    families = np.full(hue.shape, "", dtype=object)
    families[(hue <= 4) | (hue >= 168)] = "red"
    families[(hue >= 5) & (hue <= 15)] = "orange"
    families[(hue >= 16) & (hue <= 37)] = "yellow"
    families[(hue >= 38) & (hue <= 89)] = "green"
    families[(hue >= 90) & (hue <= 135)] = "blue"
    return families


def _unknown_plate_type(confidence: float = 0.0) -> dict[str, Any]:
    return {
        "plate_color": "unknown",
        "plate_type": _UNKNOWN_PLATE_TYPE,
        "plate_type_confidence": round(confidence, 3),
    }


def _classify_upright_header(plate: np.ndarray) -> dict[str, Any]:
    """Classify the header of an upright plate (header at the top)."""
    height, width = plate.shape[:2]
    if height < 4 or width < 4:
        return _unknown_plate_type()

    balanced = _white_balance(plate)
    hsv = cv2.cvtColor(balanced, cv2.COLOR_BGR2HSV)
    margin = width // 10
    centre = hsv[:, margin : max(margin + 1, width - margin)]
    search = max(1, round(height * HEADER_SEARCH_RATIO))
    min_band = max(2, height * MIN_HEADER_BAND_RATIO)

    coloured = (centre[..., 1] >= HEADER_MIN_SATURATION) & (
        centre[..., 2] >= HEADER_MIN_VALUE
    )
    band = _longest_run(coloured[:search].mean(axis=1) >= HEADER_ROW_MIN_COLOURED)

    if band is None or band[1] - band[0] < min_band:
        return _classify_grey_header(centre[:search], height)

    header = centre[band[0] : band[1]]
    pixels = header[coloured[band[0] : band[1]]]
    families = _hue_family(pixels[:, 0])
    labelled = families[families != ""]
    if labelled.size == 0:
        return _unknown_plate_type()

    names, counts = np.unique(labelled, return_counts=True)
    family = str(names[np.argmax(counts)])
    purity = float(counts.max()) / len(pixels)
    family_pixels = pixels[families == family]
    value = float(np.percentile(family_pixels[:, 2], 75))
    saturation = float(np.median(family_pixels[:, 1]))

    margin_score = 1.0
    color = family
    if family == "blue":
        boundary = (
            DARK_BLUE_SOFT_MAX_VALUE
            if saturation < DARK_BLUE_SOFT_MAX_SATURATION
            else DARK_BLUE_MAX_VALUE
        )
        color = "dark_blue" if value < boundary else "light_blue"
        margin_score = min(1.0, abs(value - boundary) / 40)
    elif family in ("orange", "yellow"):
        if saturation < BROWN_MAX_SATURATION:
            color = "brown"
        margin_score = min(1.0, abs(saturation - BROWN_MAX_SATURATION) / 40)

    confidence = purity * 0.6 + margin_score * 0.4
    if confidence < MIN_PLATE_TYPE_CONFIDENCE:
        return _unknown_plate_type(confidence)
    return {
        "plate_color": color,
        "plate_type": _PLATE_COLOR_TYPES[color],
        "plate_type_confidence": round(confidence, 3),
    }


def _classify_grey_header(top_hsv: np.ndarray, height: int) -> dict[str, Any]:
    """Detect a grey (bus) header: a dull band clearly darker than the white."""
    row_value = np.median(top_hsv[..., 2], axis=1) / WHITE_TARGET_VALUE
    row_saturation = np.median(top_hsv[..., 1], axis=1)
    low, high = GREY_VALUE_RATIO_RANGE
    grey_rows = (
        (row_saturation < GREY_MAX_SATURATION)
        & (row_value >= low)
        & (row_value <= high)
    )
    band = _longest_run(grey_rows)
    if band is None or band[1] - band[0] < max(2, height * GREY_MIN_BAND_RATIO):
        return _unknown_plate_type()

    confidence = min(1.0, (band[1] - band[0]) / (height * 0.25)) * 0.8
    if confidence < MIN_PLATE_TYPE_CONFIDENCE:
        return _unknown_plate_type(confidence)
    return {
        "plate_color": "grey",
        "plate_type": _PLATE_COLOR_TYPES["grey"],
        "plate_type_confidence": round(confidence, 3),
    }


def _orient_plate(plate: np.ndarray, orientation: str) -> np.ndarray:
    """Rotate a plate image the same way OCR found it readable."""
    last = orientation.split("+")[-1]
    if last == "counterclockwise":
        return cv2.rotate(plate, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if last == "clockwise":
        return cv2.rotate(plate, cv2.ROTATE_90_CLOCKWISE)
    if last == "upside_down":
        return cv2.rotate(plate, cv2.ROTATE_180)
    return plate


def _classify_plate_header(plate: np.ndarray) -> dict[str, Any]:
    """Classify the plate type from the header band of an upright plate."""
    return _classify_upright_header(plate)


def _classify_plate_type(
    plate: np.ndarray,
    ocr_result: dict[str, Any],
) -> dict[str, Any]:
    """Classify the plate type, turning the plate the way OCR read it.

    If no header is found that way, the plate is checked upright, as it is in
    almost every photo. OCR's orientation can be wrong on formats it reads
    poorly: a diplomatic plate (digits only) was "read" upside down as
    garbage that happened to look like a valid plate. Searching every side is
    avoided: it picks up car paint, sky or background as a "header".
    """
    orientation = ocr_result.get("ocr_orientation") or "original"
    orientations = list(dict.fromkeys([orientation, "original"]))

    result = _unknown_plate_type()
    for candidate in orientations:
        result = _classify_plate_header(_orient_plate(plate, candidate))
        if result["plate_color"] != "unknown":
            return result
    return result


def _is_arabic_letter(character: str) -> bool:
    return bool(_ARABIC_LETTER_RE.fullmatch(character))


def _plate_counts(text: str) -> tuple[int, int]:
    compact = text.replace(" ", "")
    return (
        sum(_is_arabic_letter(character) for character in compact),
        sum(character.isdigit() for character in compact),
    )


def _has_valid_plate_counts(text: str) -> bool:
    letter_count, digit_count = _plate_counts(text)
    return (
        MIN_PLATE_LETTERS <= letter_count <= MAX_PLATE_LETTERS
        and MIN_PLATE_DIGITS <= digit_count <= MAX_PLATE_DIGITS
    )


def _is_header_fragment(fragment: dict[str, Any]) -> bool:
    """Identify administrative header text without rejecting real digits."""
    text = fragment["text"].replace(" ", "")
    if text == "\u0645\u0635\u0631":
        return True
    return (
        not any(character.isdigit() for character in text)
        and fragment["colored_ratio"] >= HEADER_COLOR_RATIO
    )


def _build_text_candidate(
    fragments: list[dict[str, Any]],
    separator: str = " ",
) -> dict[str, Any] | None:
    if not fragments:
        return None

    text = separator.join(fragment["text"] for fragment in fragments)
    compact = text.replace(" ", "")
    letter_count, digit_count = _plate_counts(compact)
    confidence = sum(
        fragment["score"] * len(fragment["text"])
        for fragment in fragments
    ) / max(1, sum(len(fragment["text"]) for fragment in fragments))
    quality = (
        confidence * 0.55
        + min(len(compact), 7) / 7 * 0.15
        + (0.15 if letter_count and digit_count else 0.0)
        + (0.25 if _has_valid_plate_counts(compact) else 0.0)
    )
    return {
        "text": text,
        "fragments": fragments,
        "confidence": confidence,
        "quality": quality,
    }


def _remove_false_separator_one(text: str) -> str:
    """Remove a boundary `1` only when it repairs an impossible plate shape."""
    compact = text.replace(" ", "")
    letter_count, digit_count = _plate_counts(compact)
    if not (
        MIN_PLATE_LETTERS <= letter_count <= MAX_PLATE_LETTERS
        and digit_count == MAX_PLATE_DIGITS + 1
    ):
        return text

    candidates: list[str] = []
    for index, character in enumerate(compact):
        if character != "1":
            continue
        left = compact[index - 1] if index else ""
        right = compact[index + 1] if index + 1 < len(compact) else ""
        touches_group_boundary = (
            (_is_arabic_letter(left) and right.isdigit())
            or (left.isdigit() and _is_arabic_letter(right))
        )
        if not touches_group_boundary:
            continue
        candidate = compact[:index] + compact[index + 1 :]
        if _has_valid_plate_counts(candidate):
            candidates.append(candidate)

    return candidates[0] if len(candidates) == 1 else text


def _group_fragments_into_lines(
    fragments: list[dict[str, Any]],
) -> list[list[dict[str, Any]]]:
    """Group OCR boxes into visual rows, then read each row right-to-left."""
    lines: list[list[dict[str, Any]]] = []

    for fragment in sorted(fragments, key=lambda item: item["center_y"]):
        best_line = None
        best_distance = None

        for line in lines:
            average_y = sum(item["center_y"] for item in line) / len(line)
            average_height = sum(item["height"] for item in line) / len(line)
            distance = abs(fragment["center_y"] - average_y)
            tolerance = max(8.0, average_height * 0.65)

            if distance <= tolerance and (
                best_distance is None or distance < best_distance
            ):
                best_line = line
                best_distance = distance

        if best_line is None:
            lines.append([fragment])
        else:
            best_line.append(fragment)

    lines.sort(
        key=lambda line: sum(item["center_y"] for item in line) / len(line)
    )

    for line in lines:
        line.sort(key=lambda item: item["center_x"], reverse=True)

    return lines


def _order_character_line(line: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep Arabic letters RTL while reading consecutive digit boxes LTR."""
    ordered = []
    index = 0
    while index < len(line):
        end = index
        is_digit = line[index]["text"].isdigit()
        while end < len(line) and line[end]["text"].isdigit() == is_digit:
            end += 1
        group = line[index:end]
        ordered.extend(reversed(group) if is_digit else group)
        index = end
    return ordered


def _separate_plate_groups(text: str) -> str:
    """Add a visible separator between Arabic-letter and digit groups."""
    compact = text.replace(" ", "")
    if not compact:
        return ""

    parts = []
    current = [compact[0]]
    current_is_digit = compact[0].isdigit()
    for character in compact[1:]:
        is_digit = character.isdigit()
        if is_digit != current_is_digit:
            parts.append("".join(current))
            current = [character]
            current_is_digit = is_digit
        else:
            current.append(character)
    parts.append("".join(current))
    return " ".join(parts)


def _vehicle_type_from_fragments(fragments: list[dict[str, Any]]) -> str:
    """Letters and digits on the same row -> car; on separate rows -> motorcycle."""
    lines = _group_fragments_into_lines(fragments)
    letter_lines = {
        index for index, line in enumerate(lines)
        if any(_ARABIC_LETTER_RE.search(item["text"]) for item in line)
    }
    digit_lines = {
        index for index, line in enumerate(lines)
        if any(_DIGIT_RE.search(item["text"]) for item in line)
    }
    if not letter_lines or not digit_lines:
        return "unknown"
    if letter_lines & digit_lines:
        return "car"
    return "motorcycle"


def _reading_quality(text: str, confidence: float, count_spaces: bool = False) -> float:
    """
    Score used to pick the best reading across orientations and readers.

    count_spaces keeps the character reader's original length term, which
    counted the letter/digit group separator.
    """
    compact = text.replace(" ", "")
    has_letters = bool(_ARABIC_LETTER_RE.search(compact))
    has_digits = bool(_DIGIT_RE.search(compact))
    length = len(text) if count_spaces else len(compact)
    return (
        confidence * 0.65
        + min(length, 7) / 7 * 0.15
        + (0.15 if has_letters and has_digits else 0.0)
        + (0.25 if _has_valid_plate_counts(compact) else 0.0)
    )


def _read_characters_once(crop: np.ndarray) -> dict[str, Any] | None:
    """Read a plate with the dedicated character detector.

    The model emits one bounding box per character.  Its boxes are grouped into
    visual rows and ordered right-to-left, which is the order used on Egyptian
    plates.  Returning ``None`` deliberately asks the caller to use OCR as a
    fallback when the character reader produces no usable characters at all.
    """
    if _character_reader is None:
        return None

    with _character_reader_inference_lock:
        results = _character_reader(
            crop, verbose=False, conf=CHARACTER_READER_CONFIDENCE
        )

    fragments: list[dict[str, Any]] = []
    for result in results or []:
        names = getattr(result, "names", None) or _character_reader.names
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            continue
        for box in boxes:
            class_index = int(float(box.cls[0]))
            label = names.get(class_index, "") if isinstance(names, dict) else names[class_index]
            text = _character_from_label(label)
            if len(text) != 1:
                continue
            x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
            fragments.append(
                {
                    "text": text,
                    "score": float(box.conf[0]),
                    "center_x": (x1 + x2) / 2,
                    "center_y": (y1 + y2) / 2,
                    "height": max(1.0, y2 - y1),
                    "width": max(1.0, x2 - x1),
                    "colored_ratio": _colored_background_ratio(
                        crop, (x1, y1, x2, y2)
                    ),
                }
            )

    if not fragments:
        return None

    lines = [
        _order_character_line(line)
        for line in _group_fragments_into_lines(fragments)
    ]
    candidates = []
    registration_fragments = []
    for line in lines:
        registration_line = [
            fragment for fragment in line if not _is_header_fragment(fragment)
        ]
        registration_fragments.extend(registration_line)
        for candidate_fragments in (registration_line, line):
            candidate = _build_text_candidate(candidate_fragments, separator="")
            if candidate is not None:
                candidates.append(candidate)

    combined_candidate = _build_text_candidate(
        registration_fragments, separator=""
    )
    if combined_candidate is not None:
        candidates.append(combined_candidate)
    if not candidates:
        return None

    selected = max(candidates, key=lambda candidate: candidate["quality"])
    text = _separate_plate_groups(_remove_false_separator_one(selected["text"]))
    # Do not require a perfect 2--3 letter / 3--4 digit pattern here.  The
    # reader is intentionally allowed to return a partial plate (for example,
    # under glare or an occlusion) rather than silently being replaced by OCR.
    # One isolated box is usually detector noise and is still better handled
    # by the OCR fallback.
    if len(text) < 2:
        return None

    confidence = selected["confidence"]
    return {
        "text": text,
        "ocr_confidence": round(confidence, 3),
        "quality_score": _reading_quality(text, confidence, count_spaces=True),
        "vehicle_type": _vehicle_type_from_fragments(selected["fragments"]),
        "reading_source": "character_reader",
        "reader_valid_plate_shape": _has_valid_plate_counts(text),
    }


def _as_polygon(value: Any) -> np.ndarray | None:
    """Return an OCR polygon as a 4x2 float array, or None if unusable."""
    try:
        points = np.asarray(value, dtype=np.float32).reshape(-1, 2)
    except (TypeError, ValueError):
        return None
    return points if len(points) == 4 else None


def _estimate_text_angle(polygons: list[np.ndarray]) -> float:
    """Estimate text tilt in degrees from PaddleOCR text polygons.

    PaddleOCR orders polygon points top-left, top-right, bottom-right,
    bottom-left. The mean of the top and bottom edges gives the text direction;
    a length-weighted median keeps one bad box from skewing the result. A
    positive angle means the text slopes down to the right.
    """
    angles: list[float] = []
    weights: list[float] = []
    for points in polygons:
        direction = (points[1] - points[0]) + (points[2] - points[3])
        side = (points[3] - points[0]) + (points[2] - points[1])
        length = float(np.hypot(*direction)) / 2
        thickness = float(np.hypot(*side)) / 2
        if length < MIN_ANGLE_BOX_ASPECT * max(thickness, 1.0):
            continue
        angle = float(np.degrees(np.arctan2(direction[1], direction[0])))
        # A polygon traced in the opposite direction describes the same line.
        if angle > 90:
            angle -= 180
        elif angle <= -90:
            angle += 180
        angles.append(angle)
        weights.append(length)

    if not angles:
        return 0.0

    order = np.argsort(angles)
    sorted_angles = np.asarray(angles)[order]
    cumulative = np.cumsum(np.asarray(weights)[order])
    return float(sorted_angles[np.searchsorted(cumulative, cumulative[-1] / 2)])


def _rotate_keep_all(
    image: np.ndarray,
    angle: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate counter-clockwise by `angle` degrees without clipping corners.

    Rotating by the estimated text angle levels text that slopes down to the
    right. Returns the rotated image and the 2x3 affine matrix used.
    """
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_width = max(1, int(round(height * sin + width * cos)))
    new_height = max(1, int(round(height * cos + width * sin)))
    matrix[0, 2] += new_width / 2 - width / 2
    matrix[1, 2] += new_height / 2 - height / 2
    rotated = cv2.warpAffine(
        image,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated, matrix


def _unrotated_size(
    box_width: float,
    box_height: float,
    angle: float,
) -> tuple[float, float] | None:
    """Recover a tilted plate's true size from its axis-aligned bounding box.

    A w x h rectangle rotated by a has a bounding box of
    W = w*cos + h*sin and H = w*sin + h*cos. Solving gives w and h. The
    system is ill-conditioned near 45 degrees, so None is returned beyond
    about 40.7 degrees (cos(2a) < 0.15).
    """
    radians = np.radians(abs(angle))
    cos, sin = float(np.cos(radians)), float(np.sin(radians))
    denominator = cos * cos - sin * sin
    if denominator < 0.15:
        return None
    width = (box_width * cos - box_height * sin) / denominator
    height = (box_height * cos - box_width * sin) / denominator
    if width <= 1 or height <= 1:
        return None
    return width, height


def _deskew_crop(
    padded_crop: np.ndarray,
    plate_box: tuple[float, float, float, float],
    angle: float,
    margin: float,
) -> tuple[np.ndarray, tuple[float, float] | None]:
    """Level a tilted plate and cut it back out with `margin` padding per side.

    Rotating without clipping leaves a canvas that is mostly background, and
    PaddleOCR then tends to merge the letters and digits into one garbled box.
    Cropping to the plate's recovered size keeps the OCR input like a level
    plate crop. Returns the image and the plate's true (width, height), or
    the whole rotated canvas and None when the size cannot be recovered.
    """
    x1, y1, x2, y2 = plate_box
    rotated, matrix = _rotate_keep_all(padded_crop, angle)
    size = _unrotated_size(x2 - x1, y2 - y1, angle)
    if size is None:
        return rotated, None

    # A rotated rectangle's bounding box shares its centre.
    center_x, center_y = matrix @ np.array([(x1 + x2) / 2, (y1 + y2) / 2, 1.0])
    half_width = size[0] * (0.5 + margin)
    half_height = size[1] * (0.5 + margin)
    rotated_height, rotated_width = rotated.shape[:2]
    left = max(0, int(round(center_x - half_width)))
    top = max(0, int(round(center_y - half_height)))
    right = min(rotated_width, int(round(center_x + half_width)))
    bottom = min(rotated_height, int(round(center_y + half_height)))
    straightened = rotated[top:bottom, left:right]
    if straightened.size == 0:
        return rotated, None
    return straightened, size


def _straightened_plate(
    padded_crop: np.ndarray,
    plate_box: tuple[int, int, int, int],
    angle: float,
) -> np.ndarray:
    """Return the plate region, levelled if tilted, without the padding.

    The colour classifier inspects the crop's outer bands, so it must see the
    plate itself rather than the background in a tilted plate's corners.
    """
    x1, y1, x2, y2 = plate_box
    plate = padded_crop[y1:y2, x1:x2]
    if abs(angle) < MIN_DESKEW_ANGLE:
        return plate

    straightened, size = _deskew_crop(padded_crop, plate_box, angle, margin=0.0)
    return straightened if size is not None else plate


def _read_text_once(
    crop: np.ndarray,
    min_height: int = MIN_OCR_HEIGHT,
) -> dict[str, Any]:
    """Run PaddleOCR on one already-oriented crop, enlarged to `min_height`."""
    height, width = crop.shape[:2]
    if height < min_height:
        scale = min_height / height
        crop = cv2.resize(
            crop,
            (max(1, round(width * scale)), min_height),
            interpolation=cv2.INTER_CUBIC,
        )

    results = predict_with_ocr(crop)
    raw_fragments: list[dict[str, Any]] = []
    for result in results or []:
        payload = get_result_payload(result)
        texts = payload.get("rec_texts", [])
        scores = payload.get("rec_scores", [])
        boxes = payload.get("rec_boxes", [])
        polygons = payload.get("rec_polys", [])
        for index, text in enumerate(texts):
            raw_text = str(text)
            text = _normalize_plate_fragment(raw_text)
            if not text:
                continue

            score = float(scores[index]) if index < len(scores) else 0.0
            x1 = float(index)
            y1 = 0.0
            x2 = x1 + 1.0
            y2 = 1.0

            if index < len(boxes):
                box_values = np.asarray(boxes[index]).reshape(-1)
                if box_values.size >= 4:
                    x1, y1, x2, y2 = map(float, box_values[:4])

            polygon = (
                _as_polygon(polygons[index]) if index < len(polygons) else None
            )
            text = _repair_five_read_as_zero(crop, (x1, y1, x2, y2), text)
            raw_fragments.append(
                {
                    "text": text,
                    "score": score,
                    "bounds": (x1, y1, x2, y2),
                    "polygon": polygon,
                    "latin_only": _is_latin_only(raw_text),
                    "arabic_digits": bool(_ARABIC_INDIC_DIGIT_RE.search(raw_text)),
                }
            )

    # Newer plates repeat the registration in a small Latin row underneath
    # ("6 4 8 / G H A"). Its digits would be counted twice, so when the plate's
    # own Arabic digits were read, drop text pieces written only in Latin.
    if any(item["arabic_digits"] for item in raw_fragments):
        raw_fragments = [item for item in raw_fragments if not item["latin_only"]]

    if not raw_fragments:
        return {
            "text": "",
            "ocr_confidence": 0.0,
            "quality_score": 0.0,
            "vehicle_type": "unknown",
            "reading_source": "ocr",
            "text_angle": 0.0,
        }

    # On a tilted plate, boxes on the same row sit at different image heights,
    # so grouping by raw y splits one row in two. Measure positions along the
    # text direction (u) and across it (v) instead; for level text u, v = x, y.
    text_angle = _estimate_text_angle(
        [item["polygon"] for item in raw_fragments if item["polygon"] is not None]
    )
    theta = np.radians(text_angle)
    cos, sin = float(np.cos(theta)), float(np.sin(theta))

    fragments: list[dict[str, Any]] = []
    for item in raw_fragments:
        polygon = item["polygon"]
        x1, y1, x2, y2 = item["bounds"]
        if polygon is not None:
            center_x, center_y = map(float, polygon.mean(axis=0))
            width = float(
                np.hypot(*(polygon[1] - polygon[0]))
                + np.hypot(*(polygon[2] - polygon[3]))
            ) / 2
            height = float(
                np.hypot(*(polygon[3] - polygon[0]))
                + np.hypot(*(polygon[2] - polygon[1]))
            ) / 2
        else:
            center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
            width, height = x2 - x1, y2 - y1

        fragments.append(
            {
                "text": item["text"],
                "score": item["score"],
                "center_x": center_x * cos + center_y * sin,
                "center_y": -center_x * sin + center_y * cos,
                "height": max(1.0, height),
                "width": max(1.0, width),
                "colored_ratio": _colored_background_ratio(
                    crop, item["bounds"], polygon
                ),
            }
        )

    lines = _group_fragments_into_lines(fragments)
    line_candidates = []
    all_registration_fragments = []
    for line in lines:
        # Administrative text such as EGYPT / مصر is printed on a saturated
        # colored band. Evaluate each OCR box's background instead of cropping
        # a fixed top percentage of a potentially tilted plate.
        registration_fragments = [
            fragment for fragment in line if not _is_header_fragment(fragment)
        ]
        all_registration_fragments.extend(registration_fragments)

        # Keep the unfiltered row as a candidate too. Strong yellow lighting
        # can make the white registration area appear saturated; in that case
        # plate grammar, rather than color alone, decides which reading wins.
        for candidate_fragments in (registration_fragments, line):
            candidate = _build_text_candidate(candidate_fragments)
            if candidate is not None:
                line_candidates.append(candidate)

    # Motorcycle registrations are commonly split over multiple stacked rows.
    # Add a combined candidate so their letters and digits are not discarded by
    # the single-row path used for ordinary landscape car plates.
    combined_candidate = _build_text_candidate(all_registration_fragments)
    if combined_candidate is not None:
        line_candidates.append(combined_candidate)

    # If color classification was inconclusive, choose one visual row rather
    # than concatenating the header and registration text.
    if not line_candidates:
        for line in lines:
            candidate = _build_text_candidate(line)
            if candidate is not None:
                line_candidates.append(candidate)

    selected = max(line_candidates, key=lambda candidate: candidate["quality"])
    text = _remove_false_separator_one(selected["text"])
    confidence = selected["confidence"]
    return {
        "text": text,
        "ocr_confidence": round(confidence, 3),
        "quality_score": _reading_quality(text, confidence),
        "vehicle_type": _vehicle_type_from_fragments(selected["fragments"]),
        "reading_source": "ocr",
        "text_angle": text_angle,
    }


def _is_portrait_like(size: tuple[float, float]) -> bool:
    width, height = size
    return height >= width * ROTATION_TRIAL_MIN_HEIGHT_RATIO


def _orientation_candidates(
    crop: np.ndarray,
    plate_size: tuple[float, float] | None = None,
) -> list[tuple[str, np.ndarray]]:
    """Return useful OCR orientations for normal and side-mounted plates.

    `plate_size` is the plate's own (width, height) when known. A padded or
    straightened crop has a different shape from the plate it contains.
    """
    height, width = crop.shape[:2]
    if plate_size is None:
        plate_size = (width, height)
    candidates = [("original", crop)]

    # A normal Egyptian car plate is much wider than it is tall. A portrait or
    # near-square crop may be a motorcycle plate mounted 90 degrees in either
    # direction. Try both rotations and let OCR quality choose the result.
    if _is_portrait_like(plate_size):
        candidates.extend(
            [
                (
                    "counterclockwise",
                    cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE),
                ),
                ("clockwise", cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)),
            ]
        )

    return candidates


def _read_with_character_reader(plate: np.ndarray) -> dict[str, Any] | None:
    """Read the plate with the trained character model, before any OCR.

    The reader's result is used as-is, even when partial (glare, occlusion):
    it was trained on plate characters, so OCR should not silently replace
    it. Returns None when the reader is unavailable or finds no usable
    characters in any orientation; the caller then runs the OCR pipeline.
    """
    if plate.size == 0:
        return None

    readings = []
    for orientation, oriented_plate in _orientation_candidates(plate):
        try:
            reading = _read_characters_once(oriented_plate)
        except Exception:
            logger.exception("Plate character reader failed; falling back to OCR")
            reading = None
        if reading is not None:
            reading["orientation"] = orientation
            readings.append(reading)

    if not readings:
        return None

    best = max(readings, key=lambda reading: reading["quality_score"])
    vehicle_type = best["vehicle_type"]
    height, width = plate.shape[:2]
    if (
        _is_portrait_like((width, height))
        and _ARABIC_LETTER_RE.search(best["text"])
        and _DIGIT_RE.search(best["text"])
    ):
        vehicle_type = "motorcycle"

    return {
        "text": best["text"],
        "ocr_confidence": best["ocr_confidence"],
        "ocr_orientation": best["orientation"],
        "reading_source": "character_reader",
        "vehicle_type": vehicle_type,
        "tilt_angle": 0.0,
    }


def _read_text(
    crop: np.ndarray,
    plate_box: tuple[float, float, float, float] | None = None,
) -> dict[str, Any]:
    """Read a plate: trained character reader first, then the OCR pipeline.

    `crop` may be padded around the plate; `plate_box` is the detector box in
    crop coordinates and defaults to the whole crop. The OCR pipeline tries
    likely orientations, deskewing and enlargement, and returns the
    strongest reading.
    """
    if plate_box is None:
        plate_box = (0, 0, crop.shape[1], crop.shape[0])
    plate_size = (plate_box[2] - plate_box[0], plate_box[3] - plate_box[1])

    # The reader gets the tight plate (no padding), as it was used before.
    x1, y1, x2, y2 = (int(round(value)) for value in plate_box)
    reader_reading = _read_with_character_reader(crop[y1:y2, x1:x2])
    if reader_reading is not None:
        return reader_reading

    first = _read_text_once(crop)

    # Small plates, especially motorcycle plates with two stacked rows, have
    # text too small for OCR at the default size. If the reading is weak, try
    # larger enlargements and keep the best size for all later passes.
    ocr_height = MIN_OCR_HEIGHT
    for height in UPSCALE_RETRY_HEIGHTS:
        if first["quality_score"] >= GOOD_READING_QUALITY:
            break
        if height < crop.shape[0] * 1.2:
            continue
        enlarged = _read_text_once(crop, min_height=height)
        if enlarged["quality_score"] > first["quality_score"]:
            first, ocr_height = enlarged, height

    def read(image: np.ndarray) -> dict[str, Any]:
        return _read_text_once(image, min_height=ocr_height)

    first["orientation"] = "original"
    readings = [first]

    # The first pass's text polygons reveal the tilt. Level the crop and read
    # it again; the straightened crop is also the base for the 90-degree and
    # upside-down trials. Plain upright plates skip this extra OCR pass.
    tilt = float(first.get("text_angle", 0.0))
    if not MIN_DESKEW_ANGLE <= abs(tilt) <= MAX_DESKEW_ANGLE:
        tilt = 0.0

    base = crop
    prefix = ""
    shape_size: tuple[float, float] | None = plate_size
    if tilt:
        # shape_size is None when the tilt is too close to 45 degrees to
        # recover the plate's shape; base is then the whole rotated canvas.
        base, shape_size = _deskew_crop(
            crop, plate_box, tilt, margin=CROP_PADDING_RATIO
        )
        prefix = "deskewed+"
        straightened = read(base)

        residual = float(straightened.get("text_angle", 0.0))
        refined_tilt = tilt + residual
        if (
            straightened["quality_score"] < GOOD_READING_QUALITY
            and abs(residual) >= MIN_REFINE_ANGLE
            and abs(refined_tilt) <= MAX_DESKEW_ANGLE
        ):
            refined_base, refined_size = _deskew_crop(
                crop, plate_box, refined_tilt, margin=CROP_PADDING_RATIO
            )
            refined = read(refined_base)
            if refined["quality_score"] > straightened["quality_score"]:
                tilt, base, shape_size = refined_tilt, refined_base, refined_size
                straightened = refined

        straightened["orientation"] = "deskewed"
        readings.append(straightened)

    candidates = _orientation_candidates(base, shape_size)
    for orientation, oriented_crop in candidates[1:]:
        reading = read(oriented_crop)
        reading["orientation"] = prefix + orientation
        readings.append(reading)

    best = max(readings, key=lambda reading: reading["quality_score"])

    if best["quality_score"] < GOOD_READING_QUALITY:
        flipped = read(cv2.rotate(base, cv2.ROTATE_180))
        flipped["orientation"] = prefix + "upside_down"
        if flipped["quality_score"] > best["quality_score"] + UPSIDE_DOWN_MARGIN:
            best = flipped

    has_letters = bool(_ARABIC_LETTER_RE.search(best["text"]))
    has_digits = bool(_DIGIT_RE.search(best["text"]))

    # Classification must describe the plate in the source image, not the
    # rotated image used to make OCR readable. A motorcycle plate is commonly
    # portrait or near-square; rotating it can make its stacked registration
    # look like one horizontal OCR row and would otherwise misclassify it as a
    # car. Only apply this shape override when both registration components
    # were actually recognized.
    # The plate's true shape is used, not the tilted plate's near-square box,
    # so a strongly tilted car plate is not labelled as a motorcycle.
    vehicle_type = best["vehicle_type"]
    if (
        shape_size is not None
        and _is_portrait_like(shape_size)
        and has_letters
        and has_digits
    ):
        vehicle_type = "motorcycle"

    return {
        "text": best["text"],
        "ocr_confidence": best["ocr_confidence"],
        "ocr_orientation": best["orientation"],
        "reading_source": "ocr",
        "vehicle_type": vehicle_type,
        "tilt_angle": round(tilt, 1),
    }


def _resize_for_detection(image: np.ndarray) -> tuple[np.ndarray, float]:
    """Resize very large inputs for YOLO and return the applied scale."""
    height, width = image.shape[:2]
    longest_side = max(height, width)
    if longest_side <= MAX_IMAGE_DIMENSION:
        return image, 1.0

    scale = MAX_IMAGE_DIMENSION / longest_side
    resized = cv2.resize(
        image,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def detect(image_bytes: bytes) -> dict[str, Any]:
    """Detect plates, OCR only their original-resolution crops, and annotate."""
    total_start = time.perf_counter()
    timing_lines = ["========== PLATE DETECTION =========="]
    total_ocr_time = 0.0

    try:
        if _detector is None:
            raise FileNotFoundError(
                "License plate detection model is not available."
            )

        decode_start = time.perf_counter()
        image = cv2.imdecode(
            np.frombuffer(image_bytes, np.uint8),
            cv2.IMREAD_COLOR,
        )
        decode_time = time.perf_counter() - decode_start
        timing_lines.append(f"Image decode: {decode_time:.2f} sec")
        if image is None:
            raise ValueError("Could not decode the uploaded image.")

        height, width = image.shape[:2]
        detection_image, detection_scale = _resize_for_detection(image)
        if detection_scale < 1.0:
            timing_lines.append(
                "YOLO input resized: "
                f"{width}x{height} -> "
                f"{detection_image.shape[1]}x{detection_image.shape[0]}"
            )

        yolo_start = time.perf_counter()
        with _detector_inference_lock:
            result = _detector(detection_image, verbose=False)[0]
        yolo_time = time.perf_counter() - yolo_start
        boxes = list(result.boxes)
        timing_lines.append(f"YOLO inference: {yolo_time:.2f} sec")
        timing_lines.append(f"Detected plates: {len(boxes)}")

        annotated = image.copy()
        plates = []
        detection_height, detection_width = detection_image.shape[:2]

        for box_number, box in enumerate(boxes, start=1):
            dx1, dy1, dx2, dy2 = map(float, box.xyxy[0].tolist())
            dx1 = min(max(dx1, 0.0), float(detection_width))
            dy1 = min(max(dy1, 0.0), float(detection_height))
            dx2 = min(max(dx2, 0.0), float(detection_width))
            dy2 = min(max(dy2, 0.0), float(detection_height))

            # Map YOLO coordinates back to the original image so the API and
            # annotation remain compatible after optional input resizing.
            x1 = min(max(round(dx1 / detection_scale), 0), width)
            y1 = min(max(round(dy1 / detection_scale), 0), height)
            x2 = min(max(round(dx2 / detection_scale), 0), width)
            y2 = min(max(round(dy2 / detection_scale), 0), height)
            if x2 <= x1 or y2 <= y1:
                timing_lines.append(f"Plate {box_number} OCR: skipped empty crop")
                continue

            # Pad the tight detector box so a tilted plate's corner characters
            # stay inside the OCR crop; plate_box locates the plate within it.
            pad_x = round((x2 - x1) * CROP_PADDING_RATIO)
            pad_y = round((y2 - y1) * CROP_PADDING_RATIO)
            px1, py1 = max(x1 - pad_x, 0), max(y1 - pad_y, 0)
            px2, py2 = min(x2 + pad_x, width), min(y2 + pad_y, height)
            padded_crop = image[py1:py2, px1:px2]
            plate_box = (x1 - px1, y1 - py1, x2 - px1, y2 - py1)

            ocr_start = time.perf_counter()
            try:
                ocr_result = _read_text(padded_crop, plate_box=plate_box)
            except Exception:
                logger.exception("OCR failed for detected plate %d", box_number)
                ocr_result = {"text": "", "ocr_confidence": 0.0}
            plate_type_result = _classify_plate_type(
                _straightened_plate(
                    padded_crop, plate_box, ocr_result.get("tilt_angle", 0.0)
                ),
                ocr_result,
            )
            plate_ocr_time = time.perf_counter() - ocr_start
            total_ocr_time += plate_ocr_time
            timing_lines.append(
                f"Plate {box_number} OCR: {plate_ocr_time:.2f} sec"
            )
            reader_name = (
                "trained plate character model"
                if ocr_result.get("reading_source") == "character_reader"
                else "PaddleOCR"
            )
            timing_lines.append(f"Plate {box_number} reading source: {reader_name}")

            plate = {
                "bbox": [x1, y1, x2, y2],
                "det_confidence": round(float(box.conf[0]), 3),
                **ocr_result,
                **plate_type_result,
            }
            plates.append(plate)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (16, 185, 129), 3)
            cv2.putText(
                annotated,
                f"Plate {len(plates)}",
                (x1, max(22, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (16, 185, 129),
                2,
            )

        encoded_ok, buffer = cv2.imencode(".jpg", annotated)
        if not encoded_ok:
            raise RuntimeError("Could not encode the annotated image.")
        return {
            "plates": plates,
            "annotated_image": base64.b64encode(buffer).decode("ascii"),
        }
    finally:
        timing_lines.append(f"Total OCR: {total_ocr_time:.2f} sec")
        timing_lines.append(
            f"Total processing: {time.perf_counter() - total_start:.2f} sec"
        )
        timing_lines.append("=====================================")
        logger.info("\n".join(timing_lines))
