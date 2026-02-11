import os
import csv
import time
import traceback
from datetime import datetime
from typing import Any, Dict, List, Optional

# Local project modules (orchestrator, ai_responder, safety_ai) — import lazily where needed
# This file expects orchestrator.assign_modules_verbose, safety_ai.check_input_safety / check_output_safety,
# and ai_responder.generate_parallel (async) OR ai_responder.generate_reply (sync) to exist.

_BASE_DIR = os.path.dirname(__file__)
_LOG_DIR = os.path.join(_BASE_DIR, "logs")
os.makedirs(_LOG_DIR, exist_ok=True)

_LOG_FILE = os.path.join(_LOG_DIR, "logs.csv")
_ADAPTIVE_LOG_FILE = os.path.join(_LOG_DIR, "adaptive_log.csv")

# Stable CSV header
_LOG_FIELDS = [
    "timestamp", "input_text", "safety_status", "safety_confidence", "safety_reason",
    "modules", "confidences", "matched_keywords", "entities_detected", "routing_mode",
    "processing_time", "responses_summary", "error"
]


def _safe_log(row: Dict[str, Any], file_path: str):
    try:
        write_header = not os.path.exists(file_path)
        with open(file_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=_LOG_FIELDS)
            if write_header:
                writer.writeheader()
            writer.writerow({k: ("" if v is None else v) for k, v in row.items()})
    except Exception:
        # Logging should never crash the pipeline — print for visibility
        print("Failed to write log:", traceback.format_exc())


def _format_responses_summary(responses: Dict[str, Any], max_len_per=120) -> str:
    try:
        parts = []
        for m, r in (responses or {}).items():
            txt = r.get("text", "") if isinstance(r, dict) else str(r)
            parts.append(f"{m}:{txt[:max_len_per].replace('\\n',' ')}")
        return " || ".join(parts)[:4000]
    except Exception:
        return ""


def _ensure_event_loop():
    """
    Ensure we have an asyncio loop that we can use to run async functions.
    Streamlit sometimes has an existing loop; handle both cases.
    Returns (loop, created_flag)
    """
    try:
        import asyncio
        try:
            loop = asyncio.get_event_loop()
            # On Windows/Streamlit sometimes this returns a closed loop
            if loop.is_closed():
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                return loop, True
            return loop, False
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            return loop, True
    except Exception:
        return None, False


def AMA_pipeline(user_input: str, conversation_history: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """
    Main pipeline entrypoint.

    Returns a structured dict:
    {
      "safety_status": "safe"|"unsafe"|"error",
      "safety_confidence": float,
      "safety_reason": str,
      "modules": [...],
      "confidence": [...],
      "matched_keywords": [...],
      "responses": { module: {text, raw, generator, confidence, metadata} },
      "entities_detected": [...],
      "routing_mode": str,
      "processing_time": float,
      "error": None | str
    }
    """
    t0 = time.time()
    # Lazy import modules so missing optional deps won't fail at import time
    try:
        import safety_ai
    except Exception as e:
        # safety_ai is critical; if missing, create a safe stub
        class _StubSafety:
            @staticmethod
            def check_input_safety(text):
                return True, 1.0, "stub"

            @staticmethod
            def check_output_safety(text):
                return True, 1.0, "stub"
        safety_ai = _StubSafety()

    try:
        import orchestrator
    except Exception:
        raise RuntimeError("orchestrator module not found or failed to import.") from None

    try:
        import ai_responder
    except Exception:
        ai_responder = None  # we'll handle below

    error_msg = None
    routing_info = None
    responses_map: Dict[str, Any] = {}

    try:
        # 1) Input safety (use the input-specific check)
        try:
            if hasattr(safety_ai, "check_input_safety"):
                safe_inp, safe_conf, safe_reason = safety_ai.check_input_safety(user_input)
            else:
                # compatibility: safety_ai.check_safety
                safe_inp, safe_conf, safe_reason = safety_ai.check_safety(user_input)
        except Exception:
            # If safety module crashes, be conservative and mark as unsafe
            safe_inp, safe_conf, safe_reason = False, 0.0, "safety_error"

        if not safe_inp:
            result = {
                "safety_status": "unsafe",
                "safety_confidence": safe_conf,
                "safety_reason": safe_reason,
                "modules": [],
                "confidence": [],
                "matched_keywords": [],
                "responses": {},
                "entities_detected": [],
                "routing_mode": "blocked",
                "processing_time": round(time.time() - t0, 6)
            }
            # Log and return
            _safe_log({
                "timestamp": datetime.utcnow().isoformat(),
                "input_text": user_input,
                "safety_status": result["safety_status"],
                "safety_confidence": result["safety_confidence"],
                "safety_reason": result["safety_reason"],
                "modules": "",
                "confidences": "",
                "matched_keywords": "",
                "entities_detected": "",
                "routing_mode": result["routing_mode"],
                "processing_time": result["processing_time"],
                "responses_summary": "",
                "error": ""
            }, _LOG_FILE)
            return result

        # 2) Routing via orchestrator (verbose)
        try:
            routing_info = orchestrator.assign_modules_verbose(user_input)
        except Exception:
            # fallback: single general module
            routing_info = {
                "modules": ["general"],
                "confidences": [1.0],
                "matched_keywords": [],
                "entities_detected": [],
                "routing_mode": "fallback",
                "ml_triggered": False,
                "ner_triggered": False,
                "processing_time": 0.0
            }

        modules = routing_info.get("modules", ["general"])
        confidences = routing_info.get("confidences", routing_info.get("confidence", []))

        # 3) Generate responses (try to use async parallel generate function)
        responses_map = {}
        if ai_responder is not None:
            # prefer async parallel entrypoint if present
            if hasattr(ai_responder, "generate_parallel"):
                try:
                    loop, created = _ensure_event_loop()
                    if loop is None:
                        # fallback to synchronous single-thread generation
                        raise RuntimeError("asyncio not available")
                    coro = ai_responder.generate_parallel(modules, user_input)
                    # run coroutine to completion
                    responses = loop.run_until_complete(coro)
                    # support both shaped result (dict with 'responses') and direct mapping
                    if isinstance(responses, dict) and "responses" in responses:
                        responses_map = responses.get("responses", {})
                    elif isinstance(responses, dict):
                        # maybe mapping by module directly
                        responses_map = responses
                    else:
                        responses_map = responses or {}
                except Exception:
                    # fallback to sequential calls using generate_reply
                    responses_map = {}
                    for m in modules:
                        try:
                            if hasattr(ai_responder, "generate_reply"):
                                out = ai_responder.generate_reply(m, user_input)
                                responses_map[m] = out
                            else:
                                responses_map[m] = {"text": "[no generator available]", "raw": "", "generator": "none", "confidence": None}
                        except Exception:
                            responses_map[m] = {"text": "[error during generation]", "raw": "", "generator": "error", "confidence": None}
            else:
                # no parallel support; use generate_reply for each module
                for m in modules:
                    try:
                        if hasattr(ai_responder, "generate_reply"):
                            out = ai_responder.generate_reply(m, user_input)
                            responses_map[m] = out
                        else:
                            responses_map[m] = {"text": "[no generator available]", "raw": "", "generator": "none", "confidence": None}
                    except Exception:
                        responses_map[m] = {"text": "[error during generation]", "raw": "", "generator": "error", "confidence": None}
        else:
            # ai_responder missing entirely
            for m in modules:
                responses_map[m] = {"text": "[ai_responder not available]", "raw": "", "generator": "none", "confidence": None}

        # 4) Output safety: run stricter check on each response text
        final_responses = {}
        for mod, resp in responses_map.items():
            # resp may be a dict or a string
            if isinstance(resp, dict):
                text = resp.get("text", "") or resp.get("raw", "") or ""
            else:
                text = str(resp)
            try:
                if hasattr(safety_ai, "check_output_safety"):
                    out_safe, out_conf, out_reason = safety_ai.check_output_safety(text)
                else:
                    out_safe, out_conf, out_reason = safety_ai.check_safety(text)
            except Exception:
                out_safe, out_conf, out_reason = True, 1.0, "safety_error"

            if out_safe:
                # keep original response dict if exists, else wrap
                if isinstance(resp, dict):
                    final_responses[mod] = resp
                else:
                    final_responses[mod] = {"text": text, "raw": text, "generator": "unknown", "confidence": None}
            else:
                # hide or replace unsafe content
                final_responses[mod] = {
                    "text": "[Content blocked for safety]",
                    "raw": resp.get("raw", "") if isinstance(resp, dict) else "",
                    "generator": resp.get("generator", "unknown") if isinstance(resp, dict) else "unknown",
                    "confidence": resp.get("confidence", None) if isinstance(resp, dict) else None,
                    "safety_blocked_reason": out_reason
                }

        # 5) Build and return final structured result
        result = {
            "safety_status": "safe",
            "safety_confidence": safe_conf,
            "safety_reason": safe_reason,
            "modules": modules,
            "confidence": confidences,
            "matched_keywords": routing_info.get("matched_keywords", []),
            "responses": final_responses,
            "entities_detected": routing_info.get("entities_detected", []),
            "routing_mode": routing_info.get("routing_mode", "unknown"),
            "processing_time": round(time.time() - t0, 6),
            "error": None
        }

        # 6) Logging
        _safe_log({
            "timestamp": datetime.utcnow().isoformat(),
            "input_text": user_input,
            "safety_status": result["safety_status"],
            "safety_confidence": result.get("safety_confidence", ""),
            "safety_reason": result.get("safety_reason", ""),
            "modules": ",".join(result.get("modules", [])),
            "confidences": ",".join(str(x) for x in result.get("confidence", [])),
            "matched_keywords": ",".join(result.get("matched_keywords", [])),
            "entities_detected": ",".join(result.get("entities_detected", [])),
            "routing_mode": result.get("routing_mode", ""),
            "processing_time": result.get("processing_time", ""),
            "responses_summary": _format_responses_summary(result.get("responses", {})),
            "error": ""
        }, _LOG_FILE)

        # Also write to adaptive log
        _safe_log({
            "timestamp": datetime.utcnow().isoformat(),
            "input_text": user_input,
            "safety_status": result["safety_status"],
            "safety_confidence": result.get("safety_confidence", ""),
            "safety_reason": result.get("safety_reason", ""),
            "modules": ",".join(result.get("modules", [])),
            "confidences": ",".join(str(x) for x in result.get("confidence", [])),
            "matched_keywords": ",".join(result.get("matched_keywords", [])),
            "entities_detected": ",".join(result.get("entities_detected", [])),
            "routing_mode": result.get("routing_mode", ""),
            "processing_time": result.get("processing_time", ""),
            "responses_summary": _format_responses_summary(result.get("responses", {})),
            "error": ""
        }, _ADAPTIVE_LOG_FILE)

        return result

    except Exception as e:
        error_msg = str(e)
        traceback.print_exc()
        result = {
            "safety_status": "error",
            "safety_confidence": 0.0,
            "safety_reason": "exception",
            "modules": [],
            "confidence": [],
            "matched_keywords": [],
            "responses": {},
            "entities_detected": [],
            "routing_mode": "error",
            "processing_time": round(time.time() - t0, 6),
            "error": error_msg
        }
        _safe_log({
            "timestamp": datetime.utcnow().isoformat(),
            "input_text": user_input,
            "safety_status": result["safety_status"],
            "safety_confidence": result.get("safety_confidence", ""),
            "safety_reason": result.get("safety_reason", ""),
            "modules": "",
            "confidences": "",
            "matched_keywords": "",
            "entities_detected": "",
            "routing_mode": result.get("routing_mode", ""),
            "processing_time": result.get("processing_time", ""),
            "responses_summary": "",
            "error": error_msg
        }, _LOG_FILE)
        return result
