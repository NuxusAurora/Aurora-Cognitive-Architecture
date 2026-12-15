"""Experimental Chinese reported-question preprocessing. It sees only the query and known names."""
import re

from brain.intent import subject_key


QUOTATION = re.compile(r"[「“\"]([^」”\"]+)[」”\"]")
REPORT = re.compile(r"询问|打听|确认|了解|想知道|问的是|求证|查|问")
SEPARATOR = re.compile(r"[，,：:；;]")
CONDITIONAL = re.compile(r"如果|假如|倘若|是否由")


def focus_question(text, subjects):
    if CONDITIONAL.search(text):
        return text
    quote = QUOTATION.search(text)
    if quote and any(marker in text[:quote.start()] for marker in ("问", "说", "述", "写")):
        return quote.group(1)
    if sum(name in text for name in subjects) < 2:
        return text
    pieces = SEPARATOR.split(text)
    if len(pieces) > 1 and subject_key(pieces[-1], subjects):
        return pieces[-1]
    for marker in REPORT.finditer(text):
        remainder = text[marker.end():]
        if subject_key(remainder, subjects):
            return remainder
    return text
