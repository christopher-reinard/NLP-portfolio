import re

from src.safety_guardrails.spans import Span

IBAN_PATTERN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b")


def valid_iban(candidate: str) -> bool:
    iban = candidate.replace(" ", "")
    if not 15 <= len(iban) <= 34:
        return False
    digits = "".join(str(int(char, 36)) for char in iban[4:] + iban[:4])
    return int(digits) % 97 == 1


class RegexDetector:
    def detect(self, text: str) -> list[Span]:
        return [
            Span(match.start(), match.end(), "IBAN")
            for match in IBAN_PATTERN.finditer(text)
            if valid_iban(match.group())
        ]
