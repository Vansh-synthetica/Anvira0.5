# ai_responder.py
"""
Final production-grade ai_responder for Anvira v0.5
Author: assistant (patched for Vansh Bukkarwal / LocalHouseLLM)

- Local-first model loading from ai_models/
- Forces HF caches to project path (no C:\ usage)
- Supports causal and seq2seq models
- generate_reply(module, user_input, history=None) -> dict
- async generate_parallel(modules, user_input, history=None) -> {"responses": {...}}
- Graceful fallback when transformers/torch missing
"""

from __future__ import annotations
import os
import time
import asyncio
import concurrent.futures
import typing as t
import re
import ast
import traceback

# ---- Configuration: adjust only if you move the project ----
PROJECT_ROOT = os.path.dirname(__file__)
AI_MODELS_ROOT = os.path.join(PROJECT_ROOT, "ai_models")          # D:\AMA , LHLLM\Anvira_0.5\ai_models
GENERATORS_DIR = os.path.join(AI_MODELS_ROOT, "generators")      # ...\ai_models\generators
CACHE_DIR = AI_MODELS_ROOT                                       # HuggingFace cache root (forced)
# Force HF caches to this path so nothing goes to C:\
os.environ["HF_HOME"] = CACHE_DIR
os.environ["TRANSFORMERS_CACHE"] = CACHE_DIR
os.environ["HF_DATASETS_CACHE"] = CACHE_DIR

# ---- Model registry: map modules to local folder names (update if you rename folders) ----
MODEL_REGISTRY = {
    "general":   {"type": "causal",  "local": "general_dialo",    "hf": "microsoft/DialoGPT-small"},
    "conversation": {"type": "causal","local": "general_dialo",   "hf": "microsoft/DialoGPT-small"},
    "general_phi": {"type": "causal","local": "general_phi2",    "hf": "microsoft/phi-2"},
    "maths":     {"type": "causal",  "local": "maths_gptneo",    "hf": "EleutherAI/gpt-neo-1.3B"},
    "science":   {"type": "causal",  "local": "general_phi2",    "hf": "microsoft/phi-2"},
    "finance":   {"type": "causal",  "local": "general_phi2",    "hf": "microsoft/phi-2"},
    "law":       {"type": "causal",  "local": "law_phi2",        "hf": "microsoft/phi-2"},
    "education": {"type": "seq2seq", "local": "education_flan_t5","hf": "google/flan-t5-base"},
    "fallback":  {"type": "causal",  "local": "fallback_distilgpt2","hf": "distilgpt2"},
}
# Primary module aliases for orchestrator compatibility
ALIASES = {
    "conversation": "general",
    "general_phi": "general",
}

# ---- Runtime globals ----
_DEVICE = "cuda" if (os.environ.get("CUDA_VISIBLE_DEVICES") or (os.path.exists("/proc/driver/nvidia") if os.name != "nt" else False)) and False else None
# We'll detect torch availability lazily below. _DEVICE will be set after torch import.
_MODEL_CACHE: dict = {}  # key: module -> (tokenizer, model, source, local_path)
_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=4)


# ---- Lazy imports (transformers + torch) ----
_tf = None
_torch = None
_AutoTokenizer = None
_AutoModelForCausalLM = None
_AutoModelForSeq2SeqLM = None

def _lazy_imports() -> bool:
    global _tf, _torch, _AutoTokenizer, _AutoModelForCausalLM, _AutoModelForSeq2SeqLM, _DEVICE
    if _tf is not None:
        return True
    try:
        import torch as torch_mod
        import transformers as transformers_mod
        from transformers import AutoTokenizer as AT, AutoModelForCausalLM as AMCLM, AutoModelForSeq2SeqLM as AMS2
        _tf = transformers_mod
        _torch = torch_mod
        _AutoTokenizer = AT
        _AutoModelForCausalLM = AMCLM
        _AutoModelForSeq2SeqLM = AMS2
        # device detection after torch present
        _DEVICE = "cuda" if torch_mod.cuda.is_available() else "cpu"
        return True
    except Exception:
        _tf = None
        _torch = None
        _AutoTokenizer = None
        _AutoModelForCausalLM = None
        _AutoModelForSeq2SeqLM = None
        return False


# ---- Utilities ----
def _ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)

def _local_model_path(local_name: str) -> str:
    return os.path.join(GENERATORS_DIR, local_name)

def _is_simple_math(expr: str) -> bool:
    """Heuristic: detect purely arithmetic expressions (no letters)."""
    if not expr or re.search(r"[A-Za-z]", expr):
        return False
    return bool(re.search(r"[0-9]", expr)) and bool(re.search(r"[\+\-\*\/\^\%]", expr))

def _safe_eval_math(expr: str) -> t.Optional[str]:
    """Evaluate simple arithmetic safely using AST."""
    try:
        expr = expr.replace("^", "**")
        node = ast.parse(expr, mode="eval")
        for n in ast.walk(node):
            if not isinstance(n, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant,
                                  ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod,
                                  ast.USub, ast.UAdd, ast.FloorDiv, ast.Load)):
                return None
        value = eval(compile(node, "<ast>", "eval"), {"__builtins__": {}}, {})
        return str(value)
    except Exception:
        return None

def _postprocess_text(text: str, max_sentences: int = 3) -> str:
    if not isinstance(text, str):
        return ""
    t = text.replace("\r\n", "\n").strip()
    parts = re.split(r'(?<=[\.\?\!])\s+', t)
    parts = [p.strip() for p in parts if p.strip()]
    if len(parts) > max_sentences:
        parts = parts[:max_sentences]
    out = " ".join(parts)
    out = re.sub(r"\s+", " ", out).strip()
    return out

def _estimate_confidence_from_logits(logits) -> t.Optional[float]:
    """Heuristic: softmax of last token logits max."""
    try:
        if _torch is None or logits is None:
            return None
        if logits.dim() == 3:
            last = logits[0, -1, :]
        elif logits.dim() == 2:
            last = logits[-1, :]
        else:
            return None
        probs = _torch.softmax(last, dim=-1)
        return round(float(_torch.max(probs).cpu().item()), 4)
    except Exception:
        return None


# ---- Model loader (local-first, cache dir forced to CACHE_DIR) ----
def _load_model_for_module(module: str) -> t.Optional[t.Tuple[object, object, str, str]]:
    """
    Returns (tokenizer, model, source_tag, local_path) or None on failure.
    source_tag in {"local","huggingface"}.
    """
    # aliasing
    mod = ALIASES.get(module, module)
    # check cache
    if mod in _MODEL_CACHE:
        return _MODEL_CACHE[mod]

    # registry lookup
    info = MODEL_REGISTRY.get(mod)
    if info is None:
        return None

    local_name = info.get("local")
    hf_id = info.get("hf")
    model_type = info.get("type", "causal")
    local_path = _local_model_path(local_name) if local_name else None
    # ensure directories exist
    if local_path:
        _ensure_dir(local_path)

    # try lazy imports
    have_tf = _lazy_imports()
    if not have_tf:
        # cannot load HF models; caller should use fallback
        return None

    # 1) Try local files only (fast). Use cache_dir=CACHE_DIR so transformers won't use C:\
    try:
        if local_path and os.path.isdir(local_path) and os.listdir(local_path):
            tokenizer = _AutoTokenizer.from_pretrained(local_path, cache_dir=CACHE_DIR, local_files_only=True)
            if model_type == "seq2seq":
                model = _AutoModelForSeq2SeqLM.from_pretrained(local_path, cache_dir=CACHE_DIR, local_files_only=True)
            else:
                model = _AutoModelForCausalLM.from_pretrained(local_path, cache_dir=CACHE_DIR, local_files_only=True)
            # ensure pad token
            try:
                if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
                    tokenizer.pad_token = tokenizer.eos_token
            except Exception:
                pass
            model.to(_torch.device(_DEVICE))
            _MODEL_CACHE[mod] = (tokenizer, model, "local", local_path)
            return _MODEL_CACHE[mod]
    except Exception:
        # local load failed or incomplete; we'll try HF fallback below (which will write into CACHE_DIR)
        pass

    # 2) Fallback to HF (will store into CACHE_DIR) -- try to be explicit
    try:
        tokenizer = _AutoTokenizer.from_pretrained(hf_id, cache_dir=CACHE_DIR)
        if model_type == "seq2seq":
            model = _AutoModelForSeq2SeqLM.from_pretrained(hf_id, cache_dir=CACHE_DIR)
        else:
            model = _AutoModelForCausalLM.from_pretrained(hf_id, cache_dir=CACHE_DIR)
        try:
            if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
                tokenizer.pad_token = tokenizer.eos_token
        except Exception:
            pass
        model.to(_torch.device(_DEVICE))
        _MODEL_CACHE[mod] = (tokenizer, model, "huggingface", local_path or "")
        return _MODEL_CACHE[mod]
    except Exception:
        # final failure: return None, caller should fallback gracefully
        return None


# ---- Generation primitives ----
def _generate_from_model(tokenizer, model, model_type: str, prompt: str, max_new_tokens: int = 150) -> t.Tuple[str, t.Optional[float], dict]:
    """
    Generate text from model/tokenizer.
    Returns (raw_text, confidence, metadata)
    """
    start = time.time()
    metadata = {}
    raw_text = ""
    conf = None
    try:
        if model_type == "seq2seq":
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
            inputs = {k: v.to(_torch.device(_DEVICE)) for k, v in inputs.items()}
            with _torch.inference_mode():
                out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.7, top_p=0.9)
            raw_text = tokenizer.decode(out_ids[0], skip_special_tokens=True)
            # try to estimate confidence using forward pass
            try:
                with _torch.inference_mode():
                    out = model(**inputs)
                    logits = getattr(out, "logits", None)
                    conf = _estimate_confidence_from_logits(logits)
            except Exception:
                conf = None
        else:
            input_ids = tokenizer.encode(prompt, return_tensors="pt")
            input_ids = input_ids.to(_torch.device(_DEVICE))
            with _torch.inference_mode():
                out_ids = model.generate(input_ids, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.7, top_p=0.9, pad_token_id=getattr(tokenizer, "eos_token_id", None))
            raw_text = tokenizer.decode(out_ids[0], skip_special_tokens=True)
            # compute confidence by running model forward on input_ids
            try:
                with _torch.inference_mode():
                    out = model(**{"input_ids": input_ids})
                    logits = getattr(out, "logits", None)
                    conf = _estimate_confidence_from_logits(logits)
            except Exception:
                conf = None
    except Exception as e:
        metadata["error"] = str(e)
    metadata["time_taken"] = round(time.time() - start, 4)
    return raw_text, conf, metadata


# ---- Public API: generate_reply and generate_parallel ----
def generate_reply(module: str, user_input: str, history: t.Optional[list] = None) -> dict:
    """
    Synchronous single-module reply.
    ALWAYS returns dict with keys: text, raw, generator, confidence, metadata
    """
    start_total = time.time()
    mod = (module or "general").lower()
    # canonicalize aliasing
    mod = ALIASES.get(mod, mod)
    text_in = (user_input or "").strip()

    # 0) Simple math fast-path
    if mod == "maths" or _is_simple_math(text_in):
        eval_res = _safe_eval_math(text_in)
        if eval_res is not None:
            metadata = {"time_taken": round(time.time()-start_total,4), "tokens_used": len(text_in.split()), "device": "none", "model_source": "safe_math"}
            return {"text": f"Result: {eval_res}", "raw": eval_res, "generator": "safe_math_eval", "confidence": 0.99, "metadata": metadata}

    # 1) Try to load model for module
    loaded = _load_model_for_module(mod)
    if loaded is None:
        # fallback canned replies (guarantee response)
        canned_map = {
            "general": "Hi — I'm Anvira (fallback). I can answer simple questions. Try: 'Explain photosynthesis' or 'Solve 2+2'.",
            "conversation": "Hi — I'm Anvira. Let's chat!",
            "maths": "I can solve basic arithmetic in this fallback mode. Try: '2+2*3'.",
            "finance": "Finance fallback: I can explain basic terms like 'index fund'.",
            "science": "Science fallback: Ask about photosynthesis, atoms, gravity, or quantum basics.",
            "education": "Education fallback: I can give a short explanation or summary.",
        }
        out = canned_map.get(mod, f"[No model for {mod}] Here's a generic reply.")
        metadata = {"time_taken": round(time.time()-start_total,4), "tokens_used": len(text_in.split()), "device": "none", "model_source": "fallback_stub"}
        return {"text": out, "raw": out, "generator": "fallback_stub", "confidence": 0.5, "metadata": metadata}

    tokenizer, model, source_tag, local_path = loaded
    model_type = MODEL_REGISTRY.get(mod, {}).get("type", "causal")

    # 2) Generate from model
    try:
        raw, conf, submeta = _generate_from_model(tokenizer, model, model_type, text_in, max_new_tokens=150)
        clean = _postprocess_text(raw)
        metadata = {
            "time_taken": submeta.get("time_taken"),
            "tokens_used": len(text_in.split()),
            "device": _DEVICE if _torch is not None else "none",
            "model_source": source_tag,
            "local_path": local_path
        }
        if "error" in submeta:
            metadata["error"] = submeta["error"]
        return {
            "text": clean if clean else (raw or "[model returned empty]"),
            "raw": raw,
            "generator": local_path or MODEL_REGISTRY.get(mod, {}).get("hf"),
            "confidence": float(conf) if conf is not None else None,
            "metadata": metadata
        }
    except Exception as exc:
        # robust fallback on any unexpected error
        tb = traceback.format_exc()
        out = f"[Generation error for {mod}: falling back] {str(exc)}"
        metadata = {"time_taken": round(time.time()-start_total,4), "error": str(exc), "traceback": tb, "model_source": source_tag}
        return {"text": out, "raw": "", "generator": "error_fallback", "confidence": 0.0, "metadata": metadata}


async def generate_parallel(modules: t.List[str], user_input: str, history: t.Optional[list] = None, timeout: float = 30.0) -> dict:
    """
    Run generate_reply concurrently for each module using threadpool.
    Returns {"responses": {module: reply_dict, ...}}
    """
    loop = asyncio.get_running_loop()
    tasks = [loop.run_in_executor(_EXECUTOR, generate_reply, m, user_input, history) for m in modules]
    responses: dict = {}
    try:
        done = await asyncio.wait_for(asyncio.gather(*tasks), timeout=timeout)
        for i, res in enumerate(done):
            responses[modules[i]] = res
    except asyncio.TimeoutError:
        # attempt to gather partial results (return exceptions as fallback)
        partial = await asyncio.gather(*tasks, return_exceptions=True)
        for i, res in enumerate(partial):
            if isinstance(res, Exception):
                responses[modules[i]] = {"text": "[timeout/error in parallel generation]", "raw": "", "generator": "timeout", "confidence": 0.0, "metadata": {"error": str(res)}}
            else:
                responses[modules[i]] = res
    except Exception as e:
        # fallback sequentially
        for m in modules:
            try:
                responses[m] = generate_reply(m, user_input, history)
            except Exception as ee:
                responses[m] = {"text": "[error]", "raw": "", "generator": "fallback", "confidence": 0.0, "metadata": {"error": str(ee)}}
    return {"responses": responses}


# ---- Utility: check existence of all configured local models ----
def check_local_models() -> dict:
    """
    Returns a mapping {module: {"present": bool, "local_path": str, "has_files": bool}}
    Use this to verify which models are available locally.
    """
    result = {}
    for mod, info in MODEL_REGISTRY.items():
        local_path = _local_model_path(info.get("local")) if info.get("local") else ""
        present = os.path.isdir(local_path)
        has_files = bool(os.listdir(local_path)) if present else False
        result[mod] = {"present": present, "local_path": local_path, "has_files": has_files}
    return result


# ---- CLI quick test (safe to run) ----
if __name__ == "__main__":
    print("ai_responder: quick self-test")
    print("Cache dir forced to:", CACHE_DIR)
    print("Local models check:", check_local_models())
    # quick fallback tests
    print(generate_reply("general", "Hi there!"))
    print(generate_reply("maths", "2+3*4"))
