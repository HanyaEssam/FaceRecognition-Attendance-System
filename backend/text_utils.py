"""Small text helpers shared by the OCR and license-plate code."""

# Arabic-Indic (٠-٩) and Persian (۰-۹) digits -> ASCII 0-9.
ARABIC_DIGIT_TRANSLATION = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩"
    "۰۱۲۳۴۵۶۷۸۹",
    "01234567890123456789",
)


def normalize_digits(text) -> str:
    """Convert Arabic/Persian digits to English digits ("٣٠٥" -> "305")."""
    if not text:
        return ""
    return str(text).translate(ARABIC_DIGIT_TRANSLATION)


def env_flag(value, default=False) -> bool:
    """Parse an environment-variable style boolean ("1", "true", "yes", "on")."""
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}
