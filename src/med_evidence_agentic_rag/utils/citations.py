"""Canonical inline evidence IDs used by chat and claim evaluation."""

import re

CITATION_PATTERN = re.compile(r"\[([0-9]+)-([A-Z][.][0-9]+)\]")

INLINE_REFERENCE_PATTERN = re.compile(r"\[([A-Za-z0-9][\w.-]*)\]")
