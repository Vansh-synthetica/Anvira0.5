"""
install_models.py
Author: Vansh Bukkarwal
Project: Anvira v0.5 (Adaptive Modular AI)

Purpose:
Automates model downloads for Anvira:
- Creates folder structure under ai_models/
- Downloads and installs required models from HuggingFace
- Supports minimal and full installation modes
- Skips models if already installed
- Removes outdated GPT-2 folders if present
"""

import os
import shutil
import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoModel, AutoConfig

# Base paths
BASE_DIR = os.path.dirname(__file__)
AI_MODELS_DIR = os.path.join(BASE_DIR, "ai_models")
GEN_DIR = os.path.join(AI_MODELS_DIR, "generators")
CLS_DIR = os.path.join(AI_MODELS_DIR, "classifiers")

# Old GPT-2 folders to remove
OLD_FOLDERS = [
    os.path.join(GEN_DIR, "general_gpt2"),
    os.path.join(GEN_DIR, "education_gpt2"),
    os.path.join(GEN_DIR, "maths_gpt2"),
    os.path.join(GEN_DIR, "finance_gpt2"),
    os.path.join(GEN_DIR, "science_gpt2"),
    os.path.join(GEN_DIR, "medicine_gpt2")
]

# Models (HuggingFace IDs)
MODELS = {
    "minimal": {
        "generators": {
            "general_phi2": "microsoft/phi-2",
            "education_flan_t5": "google/flan-t5-base",
            "general_dialo": "microsoft/DialoGPT-small",
            "fallback_distilgpt2": "distilgpt2"
        },
        "classifiers": {
            "general_model": "distilbert-base-uncased",  # For routing
            "safety_models": "unitary/toxic-bert"
        }
    },
    "full": {
        "generators": {
            "law_phi2": "microsoft/phi-2",  # Same as general
            "maths_gptneo": "EleutherAI/gpt-neo-1.3B"
        },
        "classifiers": {
            "finance_model": "yiyanghkust/finbert-tone",
            "science_model": "allenai/scibert_scivocab_uncased",
            "medicine_model": "dmis-lab/biobert-base-cased-v1.1",
            "safety_models": "roberta-base"  # Secondary safety
        }
    }
}

# Helper: create directory if missing
def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

# Helper: check if model exists
def model_exists(path):
    return os.path.exists(path) and os.listdir(path)

# Helper: download model
def download_model(model_name, save_path):
    print(f"▶ Downloading {model_name} to {save_path}...")
    ensure_dir(save_path)
    try:
        AutoTokenizer.from_pretrained(model_name, cache_dir=save_path)
        AutoConfig.from_pretrained(model_name, cache_dir=save_path)
        # Detect if seq2seq or causal
        if "t5" in model_name.lower():
            AutoModelForSeq2SeqLM.from_pretrained(model_name, cache_dir=save_path)
        else:
            AutoModelForCausalLM.from_pretrained(model_name, cache_dir=save_path)
        print(f"✔ Installed: {model_name}")
    except Exception as e:
        print(f"✖ Failed to download {model_name}: {e}")

# Remove old GPT-2 folders
def remove_old_folders():
    for folder in OLD_FOLDERS:
        if os.path.exists(folder):
            shutil.rmtree(folder)
            print(f"🗑 Removed old folder: {folder}")

# Install models
def install_models(mode="minimal"):
    print(f"\n=== Anvira Model Installer ({mode.upper()} MODE) ===")
    ensure_dir(GEN_DIR)
    ensure_dir(CLS_DIR)

    remove_old_folders()

    # Download minimal models
    for name, model_id in MODELS["minimal"]["generators"].items():
        path = os.path.join(GEN_DIR, name)
        if model_exists(path):
            print(f"✔ Skipping (already exists): {name}")
        else:
            download_model(model_id, path)

    for name, model_id in MODELS["minimal"]["classifiers"].items():
        path = os.path.join(CLS_DIR, name)
        if model_exists(path):
            print(f"✔ Skipping (already exists): {name}")
        else:
            download_model(model_id, path)

    if mode == "full":
        # Download full models
        for name, model_id in MODELS["full"]["generators"].items():
            path = os.path.join(GEN_DIR, name)
            if model_exists(path):
                print(f"✔ Skipping (already exists): {name}")
            else:
                download_model(model_id, path)

        for name, model_id in MODELS["full"]["classifiers"].items():
            path = os.path.join(CLS_DIR, name)
            if model_exists(path):
                print(f"✔ Skipping (already exists): {name}")
            else:
                download_model(model_id, path)

    print("\n✅ All requested models are installed!")

# CLI
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Install Anvira models.")
    parser.add_argument("--mode", choices=["minimal", "full"], default="minimal",
                        help="Choose installation mode: minimal (default) or full")
    args = parser.parse_args()

    install_models(args.mode)
