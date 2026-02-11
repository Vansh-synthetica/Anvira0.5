import os
import re
import json
import time
import math
from typing import Any, Dict, List, Tuple, Optional

# -------------------------
# Globals / caches
# -------------------------
_BASE_DIR = os.path.dirname(__file__)
_MODULES_JSON_PATH = os.path.join(_BASE_DIR, "modules.json")
_CLASSIFIERS_DIR = os.path.join(_BASE_DIR, "ai_models", "classifiers")
_ROUTER_MODEL_DIR = os.path.join(_CLASSIFIERS_DIR, "general_model")  # expected classifier path

_CACHE: Dict[str, Any] = {
    "modules_data": None,
    "keyword_patterns": None,
    "router": None,          # (tokenizer, model) or None
    "spaCy_loaded": False,
}

# spaCy handles (lazily loaded)
_SPACY = None
_SPACY_NLP = None

# -------------------------
# Default modules.json fallback
# -------------------------
_DEFAULT_MODULES = {
    "general": {"keywords": ["hi", "hello", "hey", "chat", "help", "question"], "confidence": 1.0},
    "conversation": {"keywords": ["tell me a joke", "chat", "talk", "how are you"], "confidence": 0.95},
    "maths": {"keywords": ["solve", "calculate", "+", "-", "equation", "integral", "derivative"], "confidence": 0.95},
    "science": {"keywords": ["physics", "chemistry", "biology", "experiment", "space", "quantum"], "confidence": 0.9},
    "finance": {"keywords": ["money", "invest", "crypto", "stock", "market", "trading", "bitcoin"], "confidence": 0.9},
    "medicine": {"keywords": ["symptom", "treatment", "doctor", "medicine", "health", "disease"], "confidence": 0.85},
    "law": {"keywords": ["law", "contract", "legal", "lawsuit", "court", "regulation"], "confidence": 0.85},
    "education": {"keywords": ["teach", "learn", "lesson", "homework", "study", "explain"], "confidence": 0.85},
}

# -------------------------
# Behavior & thresholds
# -------------------------
_MAX_MODULES = 3
_MIN_KEYWORD_TRIGGER = 0.12

_KEYWORD_WEIGHT_BASE = 0.7
_ML_WEIGHT_BASE = 0.3

_NER_BOOST = 0.08
_REPEAT_KEYWORD_BONUS = 0.05
_FIRST_TOKEN_BONUS = 0.05
_PHRASE_BONUS = 0.06

# -------------------------
# Utilities
# -------------------------
def _safe_lower(s: str) -> str:
    return s.lower() if isinstance(s, str) else ""

def _tokenize(text: str) -> List[str]:
    # very lightweight english tokens (alphanum + common math symbols)
    return re.findall(r"[a-zA-Z0-9\+\-\*\/\^\%]+", _safe_lower(text))

def _load_modules_json() -> Dict[str, Dict[str, Any]]:
    if _CACHE["modules_data"] is not None:
        return _CACHE["modules_data"]

    data = None
    try:
        with open(_MODULES_JSON_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or not data:
            data = _DEFAULT_MODULES
    except Exception:
        data = _DEFAULT_MODULES

    # normalize shape
    normalized: Dict[str, Dict[str, Any]] = {}
    for mod, cfg in data.items():
        if not isinstance(cfg, dict):
            cfg = {}
        keywords = cfg.get("keywords", [])
        confidence = cfg.get("confidence", 0.8)
        if not isinstance(keywords, list):
            keywords = []
        try:
            confidence = float(confidence)
        except Exception:
            confidence = 0.8
        normalized[mod.lower()] = {"keywords": keywords, "confidence": confidence}
    _CACHE["modules_data"] = normalized
    return normalized

def _compile_keyword_patterns(modules_data: Dict[str, Dict[str, Any]]) -> Dict[str, List[re.Pattern]]:
    if _CACHE["keyword_patterns"] is not None:
        return _CACHE["keyword_patterns"]

    compiled: Dict[str, List[re.Pattern]] = {}
    for mod, cfg in modules_data.items():
        pats = []
        for kw in cfg.get("keywords", []):
            if not isinstance(kw, str) or not kw.strip():
                continue
            k = kw.strip().lower()
            if " " in k:
                pats.append(re.compile(rf"\b{re.escape(k)}\b", re.IGNORECASE))
            else:
                pats.append(re.compile(rf"\b{re.escape(k)}\b", re.IGNORECASE))
        compiled[mod] = pats
    _CACHE["keyword_patterns"] = compiled
    return compiled

# -------------------------
# Lazy imports (router + spacy)
# -------------------------
def _lazy_import_router():
    """
    Load (tokenizer, model) for the routing classifier only when needed.
    Returns None if unavailable.
    """
    if _CACHE["router"] is not None:
        return _CACHE["router"]

    try:
        import torch  # noqa: E402
        from transformers import AutoTokenizer, AutoModelForSequenceClassification  # noqa: E402
    except Exception:
        _CACHE["router"] = None
        return None

    # try load from configured local dir first, then fallback to HF id if not found
    candidates = []
    if os.path.isdir(_ROUTER_MODEL_DIR) and os.listdir(_ROUTER_MODEL_DIR):
        candidates.append(_ROUTER_MODEL_DIR)
    # optionally you can set a default remote id here if you want automatic fetch:
    # candidates.append("distilbert-base-uncased")  # not added by default to avoid network fetch
    for cand in candidates:
        try:
            tok = AutoTokenizer.from_pretrained(cand)
            mdl = AutoModelForSequenceClassification.from_pretrained(cand)
            mdl.eval()
            _CACHE["router"] = (tok, mdl)
            return _CACHE["router"]
        except Exception:
            continue

    _CACHE["router"] = None
    return None

def _lazy_import_spacy():
    """
    Load spaCy small model 'en_core_web_sm' lazily.
    Returns nlp or None.
    """
    global _SPACY, _SPACY_NLP
    if _CACHE.get("spaCy_loaded"):
        return _SPACY_NLP
    try:
        import spacy  # type: ignore
        # try loading model; if not installed, spacy.load will raise
        nlp = spacy.load("en_core_web_sm")
        _SPACY = spacy
        _SPACY_NLP = nlp
        _CACHE["spaCy_loaded"] = True
        return _SPACY_NLP
    except Exception:
        _CACHE["spaCy_loaded"] = False
        _SPACY = None
        _SPACY_NLP = None
        return None

# -------------------------
# Scoring: keyword, ML, NER
# -------------------------
def _keyword_score(text: str, tokens: List[str], modules_data: Dict[str, Dict[str, Any]], patterns: Dict[str, List[re.Pattern]]) -> Tuple[Dict[str, float], List[str]]:
    matched_keywords: List[str] = []
    scores: Dict[str, float] = {}
    if not text.strip():
        return scores, matched_keywords

    text_lc = _safe_lower(text)
    first_token = tokens[0] if tokens else ""

    for mod, cfg in modules_data.items():
        base_conf = float(cfg.get("confidence", 0.8))
        score = 0.0
        seen = set()
        for pat in patterns.get(mod, []):
            # search pattern in lowercase original
            if pat.search(text_lc):
                # keyword string for returning
                kw_raw = pat.pattern
                # add base contribution
                score += base_conf * 0.25
                # phrase bonus
                if " " in pat.pattern:
                    score += _PHRASE_BONUS
                # first token bonus
                # (approximate: if pattern contains first token)
                if first_token and re.search(rf"\b{re.escape(first_token)}\b", pat.pattern, flags=re.IGNORECASE):
                    score += _FIRST_TOKEN_BONUS
                # repetition: count occurrences
                occurrences = len(pat.findall(text_lc))
                if occurrences > 1:
                    score += min(_REPEAT_KEYWORD_BONUS * (occurrences - 1), 0.15)
                # add to matched keywords list once per pattern
                if pat.pattern not in seen:
                    seen.add(pat.pattern)
                    # simplify kw for readability
                    kw_s = re.sub(r"\\b", "", pat.pattern)
                    matched_keywords.append(kw_s.strip(r"\b").strip(r"()").strip())
        if score >= _MIN_KEYWORD_TRIGGER:
            scores[mod] = score
    # dedupe keywords preserving order
    deduped = []
    seenk = set()
    for k in matched_keywords:
        if k not in seenk:
            seenk.add(k)
            deduped.append(k)
    return scores, deduped

def _ml_scores(text: str, n_tokens: int) -> Dict[str, float]:
    """
    Use the router classifier (if present) to produce label probabilities.
    Returns dict module->prob (filtered by a dynamic threshold).
    """
    router = _lazy_import_router()
    if router is None:
        return {}

    tok, mdl = router
    try:
        import torch  # noqa: E402
        inputs = tok(text, return_tensors="pt", truncation=True, max_length=256)
        device = next(mdl.parameters()).device if hasattr(mdl, "parameters") else None
        if device is not None:
            inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            outputs = mdl(**inputs)
            probs = outputs.logits.softmax(dim=-1)[0].detach().cpu().tolist()
    except Exception:
        return {}

    # map id2label if possible
    id2label = getattr(mdl.config, "id2label", None)
    labels = []
    if isinstance(id2label, dict) and id2label:
        labels = [id2label[i].lower() for i in sorted(id2label.keys())]
    else:
        # fallback: use modules.json ordering
        labels = list(_load_modules_json().keys())

    # construct mapping
    mapping: Dict[str, float] = {}
    for idx, p in enumerate(probs[:len(labels)]):
        lbl = labels[idx].lower().strip()
        if lbl in _load_modules_json():
            mapping[lbl] = float(p)

    # threshold adaptively based on length
    thr = 0.65 if n_tokens <= 3 else (0.55 if n_tokens <= 7 else 0.50)
    mapping = {m: s for m, s in mapping.items() if s >= thr}
    return mapping

# Simple entity->module mapping for NER boost
_ENTITY_TO_MODULE = {
    "ORG": ["finance", "general"],
    "MONEY": ["finance"],
    "PERCENT": ["finance"],
    "CARDINAL": ["maths"],
    "QUANTITY": ["maths", "science"],
    "LAW": ["law"],
    "PERSON": ["general"],
    "GPE": ["general", "law"],
    "PRODUCT": ["finance", "general"],
    "EVENT": ["general"],
    "LANGUAGE": ["education", "general"],
    "WORK_OF_ART": ["education"],
}

def _ner_boosts(text: str, n_tokens: int) -> Tuple[Dict[str, float], List[str]]:
    """
    Run spaCy NER to produce small boosts for modules.
    Only runs if text length justifies it (n_tokens >= 4) to save time.
    """
    if n_tokens < 4:
        return {}, []
    nlp = _lazy_import_spacy()
    if nlp is None:
        return {}, []
    try:
        doc = nlp(text)
    except Exception:
        return {}, []

    boosts: Dict[str, float] = {}
    entities_found: List[str] = []
    for ent in doc.ents:
        entities_found.append(ent.text)
        mods = _ENTITY_TO_MODULE.get(ent.label_, [])
        for m in mods:
            boosts[m] = boosts.get(m, 0.0) + _NER_BOOST

    # cap boosts
    for m in list(boosts.keys()):
        boosts[m] = min(boosts[m], 0.20)
    return boosts, entities_found

# -------------------------
# Score fusion & helpers
# -------------------------
def _normalize_scores(scores: Dict[str, float]) -> Dict[str, float]:
    if not scores:
        return scores
    vals = list(scores.values())
    mx, mn = max(vals), min(vals)
    if math.isclose(mx, mn):
        # all equal => assign 0.5
        return {k: 0.5 for k in scores}
    return {k: (v - mn) / (mx - mn) for k, v in scores.items()}

def _top_k(scores: Dict[str, float], k: int) -> Dict[str, float]:
    return dict(sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k])

def _ml_weight_for_keyword_score(score: float) -> float:
    # adapt ml weight when keyword evidence is weak
    if score < 0.20:
        return min(0.65, _ML_WEIGHT_BASE + 0.35)
    if score < 0.35:
        return min(0.50, _ML_WEIGHT_BASE + 0.20)
    return _ML_WEIGHT_BASE

# -------------------------
# Public API
# -------------------------
def assign_modules(text: str, modules_data: Optional[Dict[str, Dict[str, Any]]] = None) -> Tuple[List[str], List[float], List[str]]:
    """
    Simple contract:
    returns (modules, confidences, matched_keywords)
    """
    verbose = assign_modules_verbose(text, modules_data)
    return verbose["modules"], verbose["confidences"], verbose["matched_keywords"]

def assign_modules_verbose(text: str, modules_data: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """
    Verbose routing result with metadata for debugging and logging.
    """
    t0 = time.time()
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    text = text.strip()
    if not text:
        return {
            "modules": ["general"],
            "confidences": [1.0],
            "matched_keywords": [],
            "routing_mode": "fallback",
            "ml_triggered": False,
            "ner_triggered": False,
            "entities_detected": [],
            "processing_time": round(time.time() - t0, 6)
        }

    tokens = _tokenize(text)
    n_tokens = len(tokens)

    data = modules_data if isinstance(modules_data, dict) and modules_data else _load_modules_json()
    patterns = _compile_keyword_patterns(data)

    # Keyword scoring
    kw_scores, matched_keywords = _keyword_score(text, tokens, data, patterns)
    kw_total = sum(kw_scores.values()) if kw_scores else 0.0

    # Decide whether to run ML router
    need_ml = (not kw_scores) or (kw_total < 0.35) or (n_tokens >= 6)
    ml_triggered = False
    ml_scores = {}
    if need_ml:
        ml_scores = _ml_scores(text, n_tokens)
        ml_triggered = bool(ml_scores)

    # NER boosts
    ner_triggered = False
    ner_boosts, entities = _ner_boosts(text, n_tokens)
    if ner_boosts:
        ner_triggered = True

    # Fuse scores
    fused: Dict[str, float] = {}
    adaptive_ml_w = _ml_weight_for_keyword_score(kw_total)
    adaptive_kw_w = 1.0 - adaptive_ml_w

    all_modules = set(data.keys())
    for m in all_modules:
        kw = kw_scores.get(m, 0.0)
        ml = ml_scores.get(m, 0.0)
        ner = ner_boosts.get(m, 0.0)

        if ml_scores:
            base = adaptive_kw_w * kw + adaptive_ml_w * ml
        else:
            base = kw

        fused[m] = base + ner

    # prune zeros
    fused = {m: s for m, s in fused.items() if s > 0.0}

    if not fused:
        # fallback to general
        general_conf = min(1.0, max(_DEFAULT_MODULES.get("general", {}).get("confidence", 0.8), 0.5))
        return {
            "modules": ["general"],
            "confidences": [round(general_conf, 4)],
            "matched_keywords": matched_keywords,
            "routing_mode": "fallback",
            "ml_triggered": ml_triggered,
            "ner_triggered": ner_triggered,
            "entities_detected": entities,
            "processing_time": round(time.time() - t0, 6)
        }

    # normalize and top-k
    fused_norm = _normalize_scores(fused)
    fused_top = _top_k(fused_norm, _MAX_MODULES)

    modules_sorted = list(fused_top.keys())
    confs_sorted = [round(fused_top[m], 4) for m in modules_sorted]

    # routing mode label
    if ml_triggered and ner_triggered:
        routing_mode = "hybrid+ner"
    elif ml_triggered:
        routing_mode = "hybrid"
    elif ner_triggered:
        routing_mode = "keyword+ner"
    else:
        routing_mode = "keyword"

    return {
        "modules": modules_sorted,
        "confidences": confs_sorted,
        "matched_keywords": matched_keywords,
        "routing_mode": routing_mode,
        "ml_triggered": ml_triggered,
        "ner_triggered": ner_triggered,
        "entities_detected": entities,
        "processing_time": round(time.time() - t0, 6)
    }

# -------------------------
# Quick self-test
# -------------------------
if __name__ == "__main__":
    tests = [
        "Hi there!",
        "Solve 2x + 5 = 17 and integrate x^2 dx",
        "Explain quantum computing and its impact on Tesla stock",
        "Draft a legal contract for partnership",
        "Symptoms of flu and recommended treatment",
        "What is P/E ratio and how to invest in crypto?",
        "Tell me a joke",
        ""
    ]
    for q in tests:
        out = assign_modules_verbose(q)
        print("\nQuery:", q)
        print("->", json.dumps(out, indent=2, ensure_ascii=False))
