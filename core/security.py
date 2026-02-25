import re
from typing import Optional

# Keep IDs and payload paths small to reduce abuse and accidental prompt bloat.
MAX_VARIANT_ID_LENGTH = 100
MAX_JMESPATH_LENGTH = 120

# rsID (e.g., rs80357065)
RSID_PATTERN = re.compile(r"^rs[0-9]{1,12}$", re.IGNORECASE)

# A pragmatic HGVS-safe character set (e.g., NM_007294.4:c.68_69delAG)
HGVS_PATTERN = re.compile(r"^[A-Za-z0-9_:.+\-()>[\]/]{1,100}$")

# Restrict to simple path selectors to avoid complex JMESPath expressions.
SAFE_JMESPATH_PATTERN = re.compile(r"^[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*$")


def normalize_variant_id(raw_variant_id: Optional[str]) -> str:
    """Validate and normalize a variant ID used in outbound API requests."""
    if raw_variant_id is None:
        raise ValueError("Variant ID is required.")

    candidate = raw_variant_id.strip()
    if not candidate:
        raise ValueError("Variant ID is required.")

    if len(candidate) > MAX_VARIANT_ID_LENGTH:
        raise ValueError("Variant ID is too long.")

    if RSID_PATTERN.fullmatch(candidate) or HGVS_PATTERN.fullmatch(candidate):
        return candidate

    raise ValueError("Variant ID format is not supported.")


def is_safe_jmespath(expression: str) -> bool:
    """Allow only simple dotted paths, like 'gnomad_af' or 'clinvar.sig'."""
    if not isinstance(expression, str):
        return False
    candidate = expression.strip()
    if not candidate or len(candidate) > MAX_JMESPATH_LENGTH:
        return False
    return SAFE_JMESPATH_PATTERN.fullmatch(candidate) is not None


def sanitize_filename_component(raw_value: str, fallback: str = "trace") -> str:
    """Return a conservative filename-safe token."""
    candidate = (raw_value or "").strip()
    candidate = re.sub(r"[^A-Za-z0-9._-]+", "_", candidate)
    candidate = candidate.strip("._-")
    if not candidate:
        return fallback
    return candidate[:80]
