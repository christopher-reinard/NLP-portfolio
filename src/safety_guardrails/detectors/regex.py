import re

from src.safety_guardrails.core.spans import Span

IBAN_PATTERN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b")
EMAIL_PATTERN = re.compile(r"[\w.%+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}")


def valid_iban(candidate: str) -> bool:
    iban = candidate.replace(" ", "")
    if not 15 <= len(iban) <= 34:
        return False
    digits = "".join(str(int(char, 36)) for char in iban[4:] + iban[:4])
    return int(digits) % 97 == 1


class RegexDetector:
    def detect(self, text: str) -> list[Span]:
        ibans = [Span(m.start(), m.end(), "IBAN") for m in IBAN_PATTERN.finditer(text) if valid_iban(m.group())]
        emails = [Span(m.start(), m.end(), "EMAIL") for m in EMAIL_PATTERN.finditer(text)]
        return ibans + emails
