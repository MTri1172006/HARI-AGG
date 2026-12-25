"""Prompt templates, target/span parsing, and multi-instance/counting guard."""

from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple

ATTR_WORDS = {
    "color", "colour", "red", "blue", "green", "yellow", "white", "black",
    "orange", "purple", "pink", "brown", "gray", "grey", "silver", "gold",
    "golden", "dark", "light", "material", "shape", "size", "left", "right",
    "front", "behind", "above", "below", "top", "bottom", "leather", "fabric",
    "rubber", "plastic", "metal", "wood", "wooden", "glass", "straw",
    "number", "text", "word", "letter", "name", "type", "kind",
}

MULTI_INSTANCE_PATTERNS = [
    r"\bhow many\b",
    r"\bcount\b",
    r"\bnumber of\b",
    r"\btotal number\b",
    r"\bboth\b",
    r"\ball the\b",
    r"\ball of the\b",
    r"\bwhich (?:one|two|three)\b",
    r"\bcompare\b",
    r"\bmore\b.*\bthan\b",
    r"\bsame (?:color|colour|type|kind|country|city|shape|material)\b",
    r"\btwo\b",
    r"\bthree\b",
    r"\bfour\b",
    r"\bseveral\b",
    r"\bmultiple\b",
    r"\bevery\b",
]
_MULTI_RE = re.compile("|".join(MULTI_INSTANCE_PATTERNS), re.IGNORECASE)

# Common irregular/regular plural nouns that frequently signal multi-instance queries
_PLURAL_EXCEPTIONS = {
    "glass", "grass", "dress", "bus", "cross", "class", "gas", "lens", "jeans",
    "pants", "scissors", "shorts", "clothes", "stairs", "news", "series",
    "species", "tennis", "chess", "campus", "focus", "status", "plus", "minus",
}


def is_multi_instance_question(question: str, phrases: Optional[Sequence[str]] = None) -> bool:
    """Detect counting, plural, or same-class comparison queries that MUST bypass tie-breaking.

    Per HARI-AAG spec (Round 8): tie-breaking selects 1 instance per phrase, which would
    discard valid instances on counting/plural/multi-same-class questions.
    """
    q = question.strip()
    if _MULTI_RE.search(q):
        return True
    if phrases:
        for ph in phrases:
            words = re.findall(r"[a-zA-Z]+", ph.lower())
            if not words:
                continue
            head = words[-1]
            if (
                len(head) > 3
                and head.endswith("s")
                and not head.endswith(("ss", "us", "is", "os"))
                and head not in _PLURAL_EXCEPTIONS
            ):
                return True
    return False


def target_extraction_prompt(question: str) -> str:
    """Few-shot text-only prompt (matching HARI v2) to extract core physical objects."""
    return (
        "Extract the physical OBJECTS that must be located to answer the question. "
        "Output only object nouns (include a short qualifier only if it identifies the object, "
        "like 'red car' when two cars exist). Never output colors, materials, or answer choices alone. "
        "1 to 3 items, comma-separated.\n\n"
        "Q: What is the color of the woman's scarf?\nA: woman's scarf\n"
        "Q: What is the material of the glove?\nA: glove\n"
        "Q: Is the dog on the left or right side of the bench?\nA: dog, bench\n"
        "Q: What is the color of the clock?\nA: clock\n\n"
        f"Q: {question}\nA:"
    )


def parse_target_phrases(raw_text: str, max_phrases: int = 3) -> List[str]:
    first_line = raw_text.strip().split("\n")[0]
    first_line = re.sub(r"^A:\s*", "", first_line, flags=re.IGNORECASE)
    items = [x.strip(" .\n\"'`-") for x in first_line.split(",")]
    clean: List[str] = []
    for item in items:
        if not item:
            continue
        if item.lower() in ATTR_WORDS:
            continue
        if item.lower() not in {c.lower() for c in clean}:
            clean.append(item)
        if len(clean) >= max_phrases:
            break
    return clean


def extract_referring_span(question: str, phrase: str) -> str:
    """Extract the local referring span around `phrase` inside `question` for causal-safe attention.

    Example:
        Q: "What is the number displayed on the sign above the entrance?"
        phrase: "sign" -> span: "the sign above the entrance"
    Falls back cleanly to `phrase` if not matched literally.
    """
    q_clean = re.sub(r"\?+$", "", question.strip())
    escaped = re.escape(phrase.strip())
    # Grab up to 2 preceding modifier words and up to 5 trailing prepositional/participial words
    pattern = re.compile(
        rf"((?:\b(?:the|a|an|this|that|top|bottom|left|right|first|second|small|large|red|blue|green|white|black|yellow)\b\s+){{0,2}}"
        rf"{escaped}"
        rf"(?:\s+(?:on|in|at|above|below|under|over|near|next to|beside|behind|in front of|to the left of|to the right of|with|wearing|holding|carrying|of)\b[^,?.]{{0,40}})?)",
        re.IGNORECASE,
    )
    m = pattern.search(q_clean)
    if m:
        span = m.group(1).strip(" ,.?")
        if len(span) >= len(phrase):
            return span
    return phrase.strip()


def unary_verify_prompt(phrase: str) -> str:
    """Legacy HARI v2 noun-only existence prompt."""
    return f"Is there a {phrase} clearly visible in this image? Answer Yes or No."


def question_conditioned_verify_prompt(question: str, phrase: str) -> str:
    """HARI-AAG Question-Conditioned Verifier prompt (used for FP32 logit margin m_loc)."""
    return (
        f"Question: {question}\n"
        f"Does this zoomed image clearly show the specific '{phrase}' and visual detail "
        f"needed to answer the question? Answer Yes or No."
    )


def causal_safe_attention_prompt(question: str, referring_span: str) -> Tuple[str, str]:
    """Causal-safe repeated-span prompt (Round 8 spec).

    Places the full question (WITHOUT MCQ options) first, then repeats `referring_span`
    at the end so causal self-attention over the repeated span tokens has full visibility
    of the entire question context while avoiding answer-token semantic bias.

    Returns (full_prompt, repeated_suffix) so the attention hook can locate the exact
    token indices of the repeated span.
    """
    q_clean = question.strip()
    span = referring_span.strip()
    prefix = f"{q_clean}\nFocus target: "
    return prefix + span, span


def mcq_prompt(question: str, options: Sequence[str]) -> str:
    letters = "ABCDEF"
    body = question.strip() + "\n" + "\n".join(
        f"{letters[i]}. {opt}" for i, opt in enumerate(options)
    )
    return body + "\nAnswer with the option's letter from the given choices directly."


def open_ended_prompt(question: str) -> str:
    return question.strip() + "\nAnswer concisely and directly based on the image."


def parse_mcq_letter(raw: str, num_options: int) -> Optional[str]:
    m = re.search(r"\b([A-E])\b", raw.upper())
    if m and "ABCDE".index(m.group(1)) < num_options:
        return m.group(1)
    return None
