
import re
from typing import Tuple
from .config import CLARIFIER_MODEL
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# load models lazily
_tokenizer = None
_t5 = None
_pipeline = None


def _get_t5():
    global _t5, _tokenizer, _pipeline
    if _t5 is None:
        _tokenizer = AutoTokenizer.from_pretrained(CLARIFIER_MODEL)
        _t5 = AutoModelForSeq2SeqLM.from_pretrained(CLARIFIER_MODEL)
        _pipeline = pipeline("text2text-generation", model=_t5, tokenizer=_tokenizer, device=-1)
    return _pipeline


def needs_clarification(query: str) -> Tuple[bool, str]:
    q = (query or "").strip().lower()
    if not q:
        return True, "empty"
    # very short queries
    words = q.split()
    if len(words) <= 2:
        return True, "too_short"

    # patterns indicating ambiguous 'movies like X' user intent
    patterns = [
        r"movies like\s+['\"]?([\w\s:!?,.-]+)['\"]?",
        r"similar to\s+['\"]?([\w\s:!?,.-]+)['\"]?",
        r"\blike\b\s+['\"]?([\w\s:!?,.-]+)['\"]?"
    ]
    for pat in patterns:
        m = re.search(pat, q)
        if m:
            title = m.group(1).strip()
            return True, f"like_title::{title}"

    # vague adjectives that often require clarification
    vague_words = ["good", "best", "nice", "popular", "famous", "recommended", "similar"]
    if any(w in q for w in vague_words):
        return True, "vague_word"

    # otherwise assume it's okay
    return False, "ok"


def generate_question(query: str, reason: str = None) -> str:
    """
    Use T5 to generate a clarifying question. Fall back to simple templates for speed.
    """
    # If the heuristic gave us the title, propose specific clarifications
    if reason and reason.startswith("like_title::"):
        title = reason.split("::", 1)[1]
        return (
            f"When you say 'movies like {title}', do you mean:\n"
            "1) similar in plot/theme (e.g., dream-related, mind-bending),\n"
            "2) similar mood/genre (e.g., thriller, action), or\n"
            "3) share cast/crew (same director or actors)?\n"
            "Please pick 1/2/3 or type your preference."
        )

    if reason == "too_short":
        return "Could you add a little detail? e.g., 'romantic comedies from the 90s' or 'sci-fi movies about time travel'."

    if reason == "vague_word":
        return "Do you mean 'popular by critics', 'popular by audience', or 'popular recently'?"

    try:
        pipe = _get_t5()
        prompt = f"Generate a clarifying question for this user request: \"{query}\""
        out = pipe(prompt, max_length=64, do_sample=False)
        text = out[0]["generated_text"]
        if not text.strip().endswith("?"):
            text = text.strip()
            if not text.endswith("?"):
                text = text + "?"
        return text
    except Exception:
        return "Could you tell me a bit more about what you want? (e.g., genre, era, mood, or example movie)"
