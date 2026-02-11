# verify_models.py
import importlib, json, traceback, os
import ai_responder

print("MODEL_REGISTRY (after auto-detect):")
print(json.dumps(ai_responder.MODEL_REGISTRY, indent=2, ensure_ascii=False))

print("\nAttempting to load model/tokenizer for each registered module (only if transformers available)...")
for mod, cfg in ai_responder.MODEL_REGISTRY.items():
    local = cfg.get("local")
    hf = cfg.get("hf")
    print(f"\nModule: {mod}\n  local: {local}\n  hf: {hf}")
    try:
        # attempt to load safely via the responder loader
        load = ai_responder._load_model_for_module(mod)  # internal, but useful for debugging
        if load:
            tok, mdl, mtype, src = load
            print(f"  LOADED: type={mtype} source={src}, tokenizer={type(tok).__name__}, model={type(mdl).__name__}")
        else:
            print("  NOT LOADED (no local model or transformers not available)")
    except Exception as e:
        print("  ERROR while loading:")
        traceback.print_exc()
