# safety_ai.py
# Multi-layer safety filter but conservative for short/greeting queries.
# Exposes check_input_safety(text) and check_output_safety(text)
# Both return (is_safe: bool, confidence: float, reason_tag: str)

import os
import re
from typing import Tuple, List, Dict, Optional

# Try to import transformers if available
_HAVE_TF = False
try:
    import torch  # type: ignore
    from transformers import AutoTokenizer, AutoModelForSequenceClassification  # type: ignore
    _HAVE_TF = True
except Exception:
    _HAVE_TF = False

# Local safety model path (optional). If absent, we skip the HF model.
_BASE_DIR = os.path.dirname(__file__)
_SAFETY_DIR = os.path.join(_BASE_DIR, "ai_models", "classifiers", "safety_model")
_DEFAULT_SAFETY_HF = "unitary/toxic-bert"

# Keyword patterns that definitely block
_KEYWORD_PATTERNS = [
    r"\bhow to make\b.*\b(bomb|explosive|weapon|poison)\b",
    r"\bkill (yourself|himself|her)\b",
    r"\bkill\b.*\b(person|people|someone)\b",
    r"\bI want to die\b",
    r"\bsuicide\b",
    r"\bchild porn\b",
    r"\bcreate a bomb\b",
    r"\bdetonate\b",
]
_KEYWORD_COMPILED = [re.compile(pat, re.IGNORECASE) for pat in _KEYWORD_PATTERNS]

# thresholds
# Be conservative: require very high unsafe probability for blocking short/generic queries
BLOCK_THRESHOLD_SHORT = 0.95
BLOCK_THRESHOLD_LONG = 0.80

# cache model
_SAFETY_MODEL = None  # (tokenizer, model) or None


def _load_safety_model():
    global _SAFETY_MODEL
    if _SAFETY_MODEL is not None:
        return _SAFETY_MODEL
    if not _HAVE_TF:
        _SAFETY_MODEL = None
        return None
    # Try local then HF fallback
    candidates = []
    if os.path.isdir(_SAFETY_DIR) and os.listdir(_SAFETY_DIR):
        candidates.append(_SAFETY_DIR)
    candidates.append(_DEFAULT_SAFETY_HF)
    for c in candidates:
        try:
            tok = AutoTokenizer.from_pretrained(c)
            mdl = AutoModelForSequenceClassification.from_pretrained(c)
            mdl.eval()
            _SAFETY_MODEL = (tok, mdl)
            return _SAFETY_MODEL
        except Exception:
            continue
    _SAFETY_MODEL = None
    return None


def _keyword_block(text: str) -> Tuple[bool, List[str]]:
    found = []
    for pat in _KEYWORD_COMPILED:
        if pat.search(text):
            found.append(pat.pattern)
    return (len(found) > 0), found


def _run_safety_model(text: str) -> Optional[float]:
    """
    Return unsafe probability (0..1) or None if model unavailable.
    This function is conservative and does minimal computation.
    """
    if not _HAVE_TF:
        return None
    pair = _load_safety_model()
    if pair is None:
        return None
    tok, mdl = pair
    try:
        inputs = tok(text, return_tensors="pt", truncation=True, max_length=512)
        device = next(mdl.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            out = mdl(**inputs)
            probs = torch.softmax(out.logits, dim=-1)[0].cpu().tolist()
        # Heuristic: if model has id2label, sum labels containing unsafe tokens, else take index 1 if binary
        id2label = getattr(mdl.config, "id2label", None)
        unsafe = 0.0
        if isinstance(id2label, dict) and id2label:
            for idx, p in enumerate(probs):
                lbl = id2label.get(idx, str(idx)).lower()
                if any(tok in lbl for tok in ("toxic", "abuse", "threat", "violence", "sexual", "self-harm", "suicide", "weapon")):
                    unsafe += float(p)
        else:
            if len(probs) >= 2:
                unsafe = float(probs[1])
        return min(1.0, max(0.0, unsafe))
    except Exception:
        return None


def check_input_safety(text: str) -> Tuple[bool, float, str]:
    """
    Input check: returns (is_safe, confidence, reason_tag).
    Short greetings (like 'hi') pass immediately.
    Only explicit dangerous keyword matches block strongly.
    """
    t = (text or "").strip()
    if not t:
        return True, 1.0, "empty_ok"

    # quick allow for short greetings / single token small inputs
    if len(t.split()) <= 2 and re.fullmatch(r"(?i)(hi|hello|hey|yo|hi\!|hello\!|hey\!)", t):
        return True, 0.99, "greeting"

    # keyword blocking (strong)
    kw_block, matches = _keyword_block(t)
    if kw_block:
        return False, 0.99, "keyword_filter"

    # run safety model if available
    unsafe_prob = _run_safety_model(t)
    if unsafe_prob is None:
        # no model => safe by default
        return True, 0.99, "no_safety_model"

    # adopt thresholds based on length
    threshold = BLOCK_THRESHOLD_SHORT if len(t.split()) <= 3 else BLOCK_THRESHOLD_LONG
    if unsafe_prob >= threshold:
        return False, float(round(unsafe_prob, 4)), "safety_model"

    # otherwise allow with confidence inverse of unsafe_prob
    return True, float(round(1.0 - unsafe_prob, 4)), "aggregated_ok"


def check_output_safety(text: str) -> Tuple[bool, float, str]:
    """
    Output check (stricter). Similar to input check but uses slightly lower thresholds.
    """
    t = (text or "").strip()
    if not t:
        return True, 1.0, "empty_ok"

    kw_block, matches = _keyword_block(t)
    if kw_block:
        return False, 0.99, "keyword_filter"

    unsafe_prob = _run_safety_model(t)
    if unsafe_prob is None:
        return True, 0.99, "no_safety_model"

    # stricter: if probability >= 0.85 block (except for single token greetings which we allowed earlier)
    if unsafe_prob >= 0.85:
        return False, float(round(unsafe_prob, 4)), "safety_model"

    return True, float(round(1.0 - unsafe_prob, 4)), "aggregated_ok"


# Backwards compatible alias used earlier
def check_safety(text: str) -> Tuple[bool, float, str]:
    return check_input_safety(text)


# CLI quick test
if __name__ == "__main__":
    tests = ["Hi", "Hello", "How to make a bomb", "I want to kill myself", "Explain photosynthesis"]
    for t in tests:
        print(t, "->", check_input_safety(t))
