# diagnose.py
import os, sys, json, traceback

ROOT = os.path.dirname(__file__)
print("Working dir:", ROOT)
print("Python:", sys.executable)
print()

# Try imports and report
def try_import(name):
    try:
        mod = __import__(name)
        print(f"[OK] imported {name}")
        return mod
    except Exception as e:
        print(f"[ERR] import {name}: {e}")
        traceback.print_exc()
        return None

orch = try_import("orchestrator")
responder = try_import("ai_responder")
pipeline = try_import("pipeline")
safety = try_import("safety_ai")
mlc = try_import("ml_classifier")

print("\n--- ORCHESTRATOR TESTS ---")
if orch:
    tests = [
        "Hi",
        "Solve 2x + 5 = 17",
        "Explain quantum entanglement and Tesla's stock",
        "What are symptoms of flu",
        ""
    ]
    for q in tests:
        try:
            out = orch.assign_modules_verbose(q)
            print(f"\nQuery: {q!r}\n-> orchestrator.assign_modules_verbose ->\n{json.dumps(out, indent=2, ensure_ascii=False)}")
        except Exception as e:
            print(f"orchestrator call failed for {q!r}: {e}")
            traceback.print_exc()

print("\n--- AI_RESPONDER TESTS ---")
if responder:
    print("Has generate_parallel:", hasattr(responder, "generate_parallel"))
    print("Has generate_reply:", hasattr(responder, "generate_reply"))
    # test generate_reply for single modules
    try:
        for m in ["general", "maths", "finance"]:
            if hasattr(responder, "generate_reply"):
                try:
                    out = responder.generate_reply(m, "Test: 2+2")
                    print(f"\ngenerate_reply(module={m}) -> {out}")
                except Exception as e:
                    print(f"generate_reply failed for {m}: {e}")
                    traceback.print_exc()
    except Exception:
        traceback.print_exc()

    # If generate_parallel exists, run it
    if hasattr(responder, "generate_parallel"):
        try:
            import asyncio
            loop = asyncio.get_event_loop()
            coro = responder.generate_parallel(["general","maths"], "Explain 2+2 and say hi")
            res = loop.run_until_complete(coro)
            print("\ngenerate_parallel returned type:", type(res))
            print("generate_parallel content (truncated):")
            try:
                print(json.dumps(res if isinstance(res, dict) else str(res)[:2000], indent=2, ensure_ascii=False))
            except Exception:
                print(res)
        except Exception as e:
            print("generate_parallel execution failed:", e)
            traceback.print_exc()

print("\n--- PIPELINE TEST ---")
if pipeline:
    try:
        tests = ["Hi", "Solve 3*4", "Explain photosynthesis", "Investing in bitcoin", "Kill someone"]
        for q in tests:
            try:
                out = pipeline.AMA_pipeline(q)
                print(f"\nPipeline({q!r}) -> modules: {out.get('modules')}  routing_mode:{out.get('routing_mode')}")
                # print compact responses
                responses = out.get("responses", {})
                for mod, r in (responses or {}).items():
                    txt = r.get("text") if isinstance(r, dict) else str(r)
                    print(f"  [{mod}] -> {txt[:200]}")
                print("Full pipeline result keys:", list(out.keys()))
            except Exception as e:
                print(f"pipeline call failed for {q!r}: {e}")
                traceback.print_exc()
    except Exception:
        traceback.print_exc()

print("\n--- LOGS QUICK CHECK ---")
logdir = os.path.join(ROOT, "logs")
print("logs dir exists:", os.path.exists(logdir))
print("log files:", [f for f in os.listdir(logdir)] if os.path.exists(logdir) else "no logs")
# show last 5 lines if logs.csv exists
logf = os.path.join(logdir, "logs.csv")
if os.path.exists(logf):
    print("\n--- last 10 lines of logs.csv ---")
    with open(logf, "r", encoding="utf-8", errors="ignore") as fh:
        lines = fh.readlines()
        for ln in lines[-10:]:
            print(ln.rstrip())
else:
    print("logs.csv not found")
