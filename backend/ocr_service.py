import cv2
import os
import re
import time
import datetime
from threading import Lock

import numpy as np
from paddleocr import PaddleOCR


# ============================================================
# CONFIGURATION
# ============================================================

CARD_WIDTH = 1000
CARD_HEIGHT = 630

# Inside the combined name/address crop:
# upper part = name
# lower part = address
NAME_ADDRESS_SPLIT_RATIO = 0.46

OCR_DEBUG = os.environ.get("OCR_DEBUG", "false").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}


# ============================================================
# LOAD PADDLEOCR
# ============================================================

print("Loading PaddleOCR...")

ocr = PaddleOCR(
    text_detection_model_name="PP-OCRv5_mobile_det",
    text_recognition_model_name="arabic_PP-OCRv5_mobile_rec",

    device="cpu",

    # Keep False because of the oneDNN error you had before
    enable_mkldnn=False,

    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
)

print("PaddleOCR loaded.")

# PaddleOCR's predictor is shared by national-ID and license-plate requests.
# Serialize prediction because a single predictor instance is not guaranteed to
# be thread-safe when FastAPI runs multiple synchronous jobs concurrently.
OCR_INFERENCE_LOCK = Lock()


def predict_with_ocr(image):
    """Run the process-wide PaddleOCR instance safely."""
    with OCR_INFERENCE_LOCK:
        return ocr.predict(image)


# ============================================================
# ARABIC DIGIT NORMALIZATION
# ============================================================

ARABIC_DIGITS = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
    "01234567890123456789"
)


def normalize_digits(text: str):
    """
    Convert Arabic/Persian digits to English digits.

    Example:
        ٣٠٥٠٢١٧٠١٠١٤٠٥

    becomes:
        30502170101405
    """

    if not text:
        return ""

    return text.translate(ARABIC_DIGITS)


def only_digits(text: str):
    """
    Keep digits only.
    """

    text = normalize_digits(text)

    return re.sub(
        r"\D",
        "",
        text
    )


# ============================================================
# EGYPTIAN NATIONAL ID VALIDATION
# ============================================================

def is_valid_egyptian_national_id(national_id):
    """
    Basic validation of Egyptian National ID structure.

    14 digits:

        C YY MM DD XXXXXXX

    C:
        2 = born in 1900s
        3 = born in 2000s
    """

    if not national_id:
        return False

    if len(national_id) != 14:
        return False

    if not national_id.isdigit():
        return False

    # First digit should normally represent century
    if national_id[0] not in ("2", "3"):
        return False

    try:

        year = int(
            national_id[1:3]
        )

        month = int(
            national_id[3:5]
        )

        day = int(
            national_id[5:7]
        )

        if national_id[0] == "2":
            full_year = 1900 + year
        else:
            full_year = 2000 + year

        # Real calendar validation
        datetime.date(
            full_year,
            month,
            day
        )

        return True

    except ValueError:
        return False


# ============================================================
# NORMALIZE CARD
# ============================================================

def normalize_card(image):
    """
    Resize uploaded card to fixed dimensions.

    This allows fixed crop coordinates to work consistently.

    This currently assumes the uploaded image is already
    mostly the ID card.
    """

    return cv2.resize(
        image,
        (CARD_WIDTH, CARD_HEIGHT),
        interpolation=cv2.INTER_AREA
    )


# ============================================================
# CROP REGIONS
# ============================================================

def crop_regions(card):
    """
    We only create TWO main OCR regions:

        1. Name + Address
        2. National ID

    This makes scanning significantly faster.
    """

    # --------------------------------------------------------
    # NAME + ADDRESS AREA
    # --------------------------------------------------------

    info_region = card[
        int(0.24 * CARD_HEIGHT):int(0.71 * CARD_HEIGHT),
        int(0.34 * CARD_WIDTH):int(0.995 * CARD_WIDTH)
    ]

    # --------------------------------------------------------
    # NATIONAL ID AREA
    #
    # Left side is excluded to avoid the Latin serial number
    # printed at the bottom-left of the card.
    # --------------------------------------------------------

    id_region = card[
        int(0.74 * CARD_HEIGHT):int(0.92 * CARD_HEIGHT),
        int(0.35 * CARD_WIDTH):int(0.995 * CARD_WIDTH)
    ]

    return {
        "info": info_region,
        "national_id": id_region
    }


# ============================================================
# IMAGE UPSCALING
# ============================================================

def upscale_region(image, scale=1.4):
    """
    Slightly enlarge text without making OCR unnecessarily slow.
    """

    return cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC
    )


# ============================================================
# PADDLE RESULT HELPER
# ============================================================

def get_result_payload(result):
    """
    Handle PaddleOCR result format.
    """

    result_data = result.json

    if callable(result_data):
        result_data = result_data()

    if not isinstance(result_data, dict):
        return {}

    if "res" in result_data:
        return result_data["res"]

    return result_data


# ============================================================
# RUN OCR
# ============================================================

def run_region_ocr(image):
    """
    Run OCR and return detected text together with:

        confidence
        bounding box
        center coordinates
    """

    if image is None:
        return []

    if image.size == 0:
        return []

    results = predict_with_ocr(image)

    items = []

    for result in results:

        payload = get_result_payload(
            result
        )

        texts = payload.get(
            "rec_texts",
            []
        )

        scores = payload.get(
            "rec_scores",
            []
        )

        boxes = payload.get(
            "rec_boxes",
            []
        )

        count = min(
            len(texts),
            len(scores),
            len(boxes)
        )

        for index in range(count):

            text = str(
                texts[index]
            ).strip()

            if not text:
                continue

            try:

                score = float(
                    scores[index]
                )

                x1, y1, x2, y2 = [
                    int(value)
                    for value in boxes[index]
                ]

            except Exception:
                continue

            width = max(
                x2 - x1,
                1
            )

            height = max(
                y2 - y1,
                1
            )

            items.append(
                {
                    "text": text,

                    "score": score,

                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,

                    "width": width,
                    "height": height,

                    "center_x": (
                        x1 + x2
                    ) / 2,

                    "center_y": (
                        y1 + y2
                    ) / 2,
                }
            )

    return items


# ============================================================
# GROUP OCR BOXES INTO ARABIC LINES
# ============================================================

def group_items_into_lines(items):
    """
    Group OCR boxes that belong to the same horizontal line.

    Arabic text is reconstructed right -> left.
    """

    if not items:
        return []

    sorted_items = sorted(
        items,
        key=lambda item:
        item["center_y"]
    )

    groups = []

    for item in sorted_items:

        placed = False

        for group in groups:

            average_y = sum(
                member["center_y"]
                for member in group
            ) / len(group)

            average_height = sum(
                member["height"]
                for member in group
            ) / len(group)

            tolerance = max(
                average_height * 0.60,
                item["height"] * 0.60,
                8
            )

            if abs(
                item["center_y"]
                -
                average_y
            ) <= tolerance:

                group.append(
                    item
                )

                placed = True

                break

        if not placed:

            groups.append(
                [item]
            )

    # Sort lines vertically
    groups = sorted(
        groups,
        key=lambda group:
        sum(
            item["center_y"]
            for item in group
        ) / len(group)
    )

    final_lines = []

    for group in groups:

        # Arabic word ordering
        group = sorted(
            group,
            key=lambda item:
            item["center_x"],
            reverse=True
        )

        text = " ".join(
            item["text"]
            for item in group
            if item["text"]
        )

        confidence = sum(
            item["score"]
            for item in group
        ) / len(group)

        center_y = sum(
            item["center_y"]
            for item in group
        ) / len(group)

        final_lines.append(
            {
                "text": text.strip(),
                "confidence": confidence,
                "center_y": center_y,
                "items": group,
            }
        )

    return final_lines


# ============================================================
# CONFIDENCE
# ============================================================

def calculate_confidence(items):

    if not items:
        return 0.0

    confidence = sum(
        item["score"]
        for item in items
    ) / len(items)

    return round(
        confidence,
        3
    )


# ============================================================
# CLEAN TEXT
# ============================================================

def clean_text(text):

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ============================================================
# NAME + ADDRESS EXTRACTION
# ============================================================

def extract_name_and_address(info_region):
    """
    ONE OCR pass for both name and address.
    """

    enlarged = upscale_region(
        info_region,
        scale=1.4
    )

    items = run_region_ocr(
        enlarged
    )

    lines = group_items_into_lines(
        items
    )

    if not lines:

        return {
            "name": "",
            "address": "",

            "name_confidence": 0,
            "address_confidence": 0,

            "name_lines": [],
            "address_lines": [],
            "all_lines": [],
        }

    region_height = enlarged.shape[0]

    name_lines = []
    address_lines = []

    ignore_phrases = [
        "جمهورية مصر العربية",
        "بطاقة تحقيق الشخصية",
        "تحقيق الشخصية",
        "بطاقة",
    ]

    for line in lines:

        text = clean_text(
            line["text"]
        )

        if not text:
            continue

        # ----------------------------------------------------
        # Remove heading text
        # ----------------------------------------------------

        should_ignore = any(
            phrase in text
            for phrase in ignore_phrases
        )

        if should_ignore:
            continue

        y_ratio = (
            line["center_y"]
            /
            region_height
        )

        digits = only_digits(
            text
        )

        # ----------------------------------------------------
        # NAME
        # ----------------------------------------------------

        if y_ratio < NAME_ADDRESS_SPLIT_RATIO:

            if len(digits) < 6:

                name_lines.append(
                    line
                )

        # ----------------------------------------------------
        # ADDRESS
        # ----------------------------------------------------

        else:

            # Ignore National ID-like numeric text
            if len(digits) >= 10:
                continue

            address_lines.append(
                line
            )

    # ========================================================
    # NAME
    # ========================================================

    name = " ".join(
        line["text"]
        for line in name_lines
    )

    name = clean_text(
        name
    )

    # ========================================================
    # ADDRESS
    # ========================================================

    address = " ".join(
        line["text"]
        for line in address_lines
    )

    address = clean_text(
        address
    )

    # ========================================================
    # NAME CONFIDENCE
    # ========================================================

    if name_lines:

        name_confidence = sum(
            line["confidence"]
            for line in name_lines
        ) / len(name_lines)

    else:

        name_confidence = 0

    # ========================================================
    # ADDRESS CONFIDENCE
    # ========================================================

    if address_lines:

        address_confidence = sum(
            line["confidence"]
            for line in address_lines
        ) / len(address_lines)

    else:

        address_confidence = 0

    return {
        "name": name,

        "address": address,

        "name_confidence": round(
            name_confidence,
            3
        ),

        "address_confidence": round(
            address_confidence,
            3
        ),

        "name_lines": [
            line["text"]
            for line in name_lines
        ],

        "address_lines": [
            line["text"]
            for line in address_lines
        ],

        "all_lines": [
            line["text"]
            for line in lines
        ],
    }


# ============================================================
# NATIONAL ID PREPROCESSING
# ============================================================

def preprocess_national_id(id_region):
    """
    Enhance National ID area before OCR.
    """

    enlarged = cv2.resize(
        id_region,
        None,
        fx=2,
        fy=2,
        interpolation=cv2.INTER_CUBIC
    )

    gray = cv2.cvtColor(
        enlarged,
        cv2.COLOR_BGR2GRAY
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(
        gray
    )

    enhanced_bgr = cv2.cvtColor(
        enhanced,
        cv2.COLOR_GRAY2BGR
    )

    return enhanced_bgr


# ============================================================
# BUILD NATIONAL ID CANDIDATES
# ============================================================

def build_national_id_candidates(items):
    """
    PaddleOCR may split a National ID into multiple boxes.

    We create several possible orderings and later choose the
    candidate that follows Egyptian National ID structure.
    """

    if not items:
        return []

    candidates = []

    # --------------------------------------------------------
    # 1. INDIVIDUAL RAW OCR VALUES
    #
    # Important because Paddle may already recognize the
    # complete National ID correctly in one text box.
    # --------------------------------------------------------

    for item in items:

        digits = only_digits(
            item["text"]
        )

        if digits:
            candidates.append(
                digits
            )

    # --------------------------------------------------------
    # 2. ORIGINAL PADDLE ORDER
    # --------------------------------------------------------

    original_text = "".join(
        item["text"]
        for item in items
    )

    original_digits = only_digits(
        original_text
    )

    if original_digits:

        candidates.append(
            original_digits
        )

    # --------------------------------------------------------
    # 3. LEFT -> RIGHT
    # --------------------------------------------------------

    left_to_right = sorted(
        items,
        key=lambda item:
        item["center_x"]
    )

    left_to_right_text = "".join(
        item["text"]
        for item in left_to_right
    )

    ltr_digits = only_digits(
        left_to_right_text
    )

    if ltr_digits:

        candidates.append(
            ltr_digits
        )

    # --------------------------------------------------------
    # 4. RIGHT -> LEFT
    # --------------------------------------------------------

    right_to_left = sorted(
        items,
        key=lambda item:
        item["center_x"],
        reverse=True
    )

    right_to_left_text = "".join(
        item["text"]
        for item in right_to_left
    )

    rtl_digits = only_digits(
        right_to_left_text
    )

    if rtl_digits:

        candidates.append(
            rtl_digits
        )

    # --------------------------------------------------------
    # 5. GROUPED LINES
    # --------------------------------------------------------

    lines = group_items_into_lines(
        items
    )

    for line in lines:

        digits = only_digits(
            line["text"]
        )

        if digits:
            candidates.append(
                digits
            )

    # --------------------------------------------------------
    # REMOVE DUPLICATES
    # --------------------------------------------------------

    unique_candidates = []

    for candidate in candidates:

        if (
            candidate
            and
            candidate not in unique_candidates
        ):

            unique_candidates.append(
                candidate
            )

    return unique_candidates


# ============================================================
# CHOOSE VALID NATIONAL ID
# ============================================================

def choose_national_id(candidates):
    """
    Choose a valid Egyptian National ID from OCR candidates.
    """

    # --------------------------------------------------------
    # FIRST:
    # choose candidates that are exactly 14 digits
    # AND structurally valid
    # --------------------------------------------------------

    for candidate in candidates:

        if is_valid_egyptian_national_id(
            candidate
        ):

            return candidate

    return ""


# ============================================================
# NATIONAL ID EXTRACTION
# ============================================================

def extract_national_id(id_region):
    """
    Normally uses ONE OCR pass.

    Only uses an additional fallback if the first OCR pass
    cannot produce a valid Egyptian National ID.
    """

    # ========================================================
    # FAST PASS
    # ========================================================

    processed = preprocess_national_id(
        id_region
    )

    items = run_region_ocr(
        processed
    )

    confidence = calculate_confidence(
        items
    )

    raw_texts = [
        item["text"]
        for item in items
    ]

    candidates = build_national_id_candidates(
        items
    )

    national_id = choose_national_id(
        candidates
    )

    # ========================================================
    # SUCCESS - NO FALLBACK
    # ========================================================

    if national_id:

        return {
            "text": national_id,

            "confidence": confidence,

            "valid": True,

            "raw": raw_texts,

            "candidates": candidates,

            "used_fallback": False,
        }

    # ========================================================
    # FALLBACK
    #
    # Run only if first pass failed.
    # ========================================================

    fallback_image = cv2.resize(
        id_region,
        None,
        fx=2,
        fy=2,
        interpolation=cv2.INTER_CUBIC
    )

    fallback_items = run_region_ocr(
        fallback_image
    )

    fallback_confidence = calculate_confidence(
        fallback_items
    )

    fallback_raw = [
        item["text"]
        for item in fallback_items
    ]

    fallback_candidates = build_national_id_candidates(
        fallback_items
    )

    # Combine candidates from both passes
    combined_candidates = []

    for candidate in (
        candidates
        +
        fallback_candidates
    ):

        if candidate not in combined_candidates:

            combined_candidates.append(
                candidate
            )

    national_id = choose_national_id(
        combined_candidates
    )

    if national_id:

        return {
            "text": national_id,

            "confidence": fallback_confidence,

            "valid": True,

            "raw":
                raw_texts
                +
                fallback_raw,

            "candidates":
                combined_candidates,

            "used_fallback": True,
        }

    # ========================================================
    # FAIL SAFELY
    #
    # Do not return a potentially incorrect National ID.
    # ========================================================

    return {
        "text": "",

        "confidence": max(
            confidence,
            fallback_confidence
        ),

        "valid": False,

        "raw":
            raw_texts
            +
            fallback_raw,

        "candidates":
            combined_candidates,

        "used_fallback": True,
    }


# ============================================================
# MAIN FUNCTION
# ============================================================

def extract_id_data(image_bytes: bytes):
    """
    Main FastAPI OCR function.

    Normal flow:

        Uploaded image

             ↓

        Normalize card

             ↓

        OCR #1
        Name + Address

             ↓

        OCR #2
        National ID

             ↓

        Return structured JSON
    """

    total_start = time.perf_counter()

    # ========================================================
    # DECODE IMAGE
    # ========================================================

    image_array = np.frombuffer(
        image_bytes,
        dtype=np.uint8
    )

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if image is None:

        raise ValueError(
            "Could not read uploaded image."
        )

    # ========================================================
    # NORMALIZE
    # ========================================================

    card = normalize_card(
        image
    )

    # ========================================================
    # CROP
    # ========================================================

    regions = crop_regions(
        card
    )

    # ========================================================
    # OCR PASS #1
    #
    # NAME + ADDRESS
    # ========================================================

    info_start = time.perf_counter()

    info_result = extract_name_and_address(
        regions["info"]
    )

    info_time_ms = (
        time.perf_counter()
        -
        info_start
    ) * 1000

    # ========================================================
    # OCR PASS #2
    #
    # NATIONAL ID
    # ========================================================

    id_start = time.perf_counter()

    national_id_result = extract_national_id(
        regions["national_id"]
    )

    id_time_ms = (
        time.perf_counter()
        -
        id_start
    ) * 1000

    # ========================================================
    # OVERALL CONFIDENCE
    # ========================================================

    confidence_values = []

    if (
        info_result["name_confidence"]
        > 0
    ):

        confidence_values.append(
            info_result[
                "name_confidence"
            ]
        )

    if (
        info_result["address_confidence"]
        > 0
    ):

        confidence_values.append(
            info_result[
                "address_confidence"
            ]
        )

    if (
        national_id_result["confidence"]
        > 0
    ):

        confidence_values.append(
            national_id_result[
                "confidence"
            ]
        )

    if confidence_values:

        overall_confidence = (
            sum(confidence_values)
            /
            len(confidence_values)
        )

    else:

        overall_confidence = 0.0

    # ========================================================
    # RAW OCR
    #
    # Reuse existing OCR results.
    #
    # DO NOT OCR whole card again.
    # ========================================================

    raw_lines = []

    raw_lines.extend(
        info_result[
            "all_lines"
        ]
    )

    raw_lines.extend(
        national_id_result[
            "raw"
        ]
    )

    unique_raw_lines = []

    for line in raw_lines:

        line = str(
            line
        ).strip()

        if (
            line
            and
            line not in unique_raw_lines
        ):

            unique_raw_lines.append(
                line
            )

    # ========================================================
    # TOTAL TIME
    # ========================================================

    total_time_ms = (
        time.perf_counter()
        -
        total_start
    ) * 1000

    # Keep request logging privacy-safe. Full OCR values and candidates
    # remain available in the returned debug object for local development.
    if OCR_DEBUG:
        print(
            "National ID OCR completed:",
            f"info={info_time_ms:.0f}ms",
            f"id={id_time_ms:.0f}ms",
            f"total={total_time_ms:.0f}ms",
            "valid=",
            national_id_result["valid"],
            "fallback=",
            national_id_result["used_fallback"],
        )

    # ========================================================
    # RETURN TO FASTAPI
    # ========================================================

    return {
        # ----------------------------------------------------
        # MAIN VISITOR FIELDS
        # ----------------------------------------------------

        "name":
            info_result[
                "name"
            ],

        "national_id":
            national_id_result[
                "text"
            ],

        "address":
            info_result[
                "address"
            ],

        # ----------------------------------------------------
        # GENERAL CONFIDENCE
        # ----------------------------------------------------

        "confidence": round(
            overall_confidence,
            3
        ),

        # ----------------------------------------------------
        # RAW OCR
        # ----------------------------------------------------

        "ocr_lines":
            unique_raw_lines,

        # ----------------------------------------------------
        # NATIONAL ID VALIDATION
        # ----------------------------------------------------

        "national_id_valid":
            national_id_result[
                "valid"
            ],

        # ----------------------------------------------------
        # FIELD CONFIDENCE
        # ----------------------------------------------------

        "field_confidence": {
            "name":
                info_result[
                    "name_confidence"
                ],

            "address":
                info_result[
                    "address_confidence"
                ],

            "national_id":
                national_id_result[
                    "confidence"
                ],
        },

        # ----------------------------------------------------
        # PERFORMANCE
        # ----------------------------------------------------

        "performance": {
            "info_ocr_ms":
                round(
                    info_time_ms
                ),

            "national_id_ocr_ms":
                round(
                    id_time_ms
                ),

            "total_ms":
                round(
                    total_time_ms
                ),

            "national_id_fallback_used":
                national_id_result[
                    "used_fallback"
                ],
        },

        # ----------------------------------------------------
        # DEBUG
        # ----------------------------------------------------

        "debug": {
            "name_lines":
                info_result[
                    "name_lines"
                ],

            "address_lines":
                info_result[
                    "address_lines"
                ],

            "national_id_raw":
                national_id_result[
                    "raw"
                ],

            "national_id_candidates":
                national_id_result[
                    "candidates"
                ],
        },
    }
