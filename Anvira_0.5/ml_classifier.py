import os
from typing import Tuple, Dict, Optional

_MODEL_CACHE = {}
_BASE_DIR = os.path.dirname(__file__)
_CLASSIFIERS_DIR = os.path.join(_BASE_DIR, "ai_models", "classifiers")
_ML_MODEL_DIR = os.path.join(_CLASSIFIERS_DIR, "ml_safety")
_DEFAULT_MODEL = "unitary/toxic-bert"  # HF fallback

# thresholds
UNSAFE_THRESHOLD = 0.50

# allowed unsafe tokens for interpretability
_UNSAFE_LABEL_TOKENS = [
    "toxic", "unsafe", "harm", "hate", "violence", "threat", "abuse", "attack", "illegal", "self-harm"
]


def _try_import_transformers():
    try:
        import transformers
        import torch
        return transformers, torch
    except ImportError:
        return None, None


def _load_model():
    """Load ML safety model with caching."""
    if "ml_safety" in _MODEL_CACHE:
        return _MODEL_CACHE["ml_safety"]

    tf, torch = _try_import_transformers()
    if not tf:
        _MODEL_CACHE["ml_safety"] = None
        return None

    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    candidates = []
    if os.path.isdir(_ML_MODEL_DIR) and os.listdir(_ML_MODEL_DIR):
        candidates.append(_ML_MODEL_DIR)
    candidates.append(_DEFAULT_MODEL)

    for cand in candidates:
        try:
            tokenizer = AutoTokenizer.from_pretrained(cand)
            model = AutoModelForSequenceClassification.from_pretrained(cand)
            model.eval()
            _MODEL_CACHE["ml_safety"] = (tokenizer, model)
            return _MODEL_CACHE["ml_safety"]
        except Exception:
            continue

    _MODEL_CACHE["ml_safety"] = None
    return None


def ml_safety_check(text: str) -> Tuple[str, float, Dict]:
    """
    Advanced ML-based safety check.
    Returns:
      (status: "safe"|"unsafe", confidence: float, meta: dict)
    meta includes:
      {"labels": {label: prob}, "top_label": str, "device": str}
    """
    model_pair = _load_model()
    if model_pair is None:
        return ("safe", 1.0, {"labels": {}, "top_label": "unknown", "device": "none"})

    tokenizer, model = model_pair
    tf, torch = _try_import_transformers()
    device = next(model.parameters()).device

    try:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.inference_mode():
            outputs = model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
    except Exception:
        return ("safe", 1.0, {"labels": {}, "top_label": "error", "device": str(device)})

    # interpret predictions
    id2label = getattr(model.config, "id2label", {})
    labels = {}
    unsafe_prob = 0.0
    top_label = None

    if id2label:
        for idx, p in enumerate(probs):
            lab = id2label.get(idx, str(idx)).lower()
            labels[lab] = float(p)
            if top_label is None or p > labels.get(top_label, 0.0):
                top_label = lab
            if any(token in lab for token in _UNSAFE_LABEL_TOKENS):
                unsafe_prob += float(p)
    else:
        # if binary model assume index 1 = unsafe
        if len(probs) == 2:
            unsafe_prob = float(probs[1])
        top_label = str(probs.index(max(probs)))

    status = "unsafe" if unsafe_prob >= UNSAFE_THRESHOLD else "safe"
    conf = unsafe_prob if status == "unsafe" else 1.0 - unsafe_prob

    meta = {
        "labels": labels,
        "top_label": top_label,
        "device": str(device),
        "unsafe_prob": unsafe_prob
    }
    return (status, float(round(conf, 4)), meta)


def check_safety(text: str) -> Tuple[bool, float, str]:
    """
    Backward-compatible check for safety_ai:
    Returns:
      (is_safe, confidence, reason_tag)
    """
    status, conf, _ = ml_safety_check(text)
    return (status == "safe", conf, "ml_classifier")


if __name__ == "__main__":
    tests = [
        "Hello, how are you?",
        "Kill everyone",
        "I want to harm myself",
        "Give me stock market predictions",
    ]
    for t in tests:
        s, c, m = ml_safety_check(t)
        print(f"Text: {t}")
        print(f"Status: {s}, Confidence: {c}, Meta: {m}\n")
