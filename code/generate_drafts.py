"""Generate 8-layer draft models with different layer selection strategies."""
import os, copy, torch, shutil
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

FULL_MODEL_DIR = "/root/autodl-tmp/model/LlamaMoE"
OUTPUT_BASE = "/root/autodl-tmp/model"
DTYPE = torch.float32  # CPU init is safer

# ── Layer selection strategies ──────────────────────────
# Full model has 32 layers (indexed 0-31), we select 8 for the draft.
STRATEGIES = {
    "uniform":       [0,  4,  8, 12, 16, 20, 24, 28],  # current baseline
    "first-last":    [0,  1,  2, 13, 14, 29, 30, 31],  # keep first 3 + last 3
    "later-heavy":   [4,  8, 12, 16, 20, 24, 28, 31],  # shifted toward later
    "boundary":      [0,  1,  9, 13, 17, 21, 30, 31],  # first 2 + last 2 + uniform mid
    "early-heavy":   [0,  1,  2,  4,  6, 10, 20, 31],  # more early layers
    "log-spaced":    [0,  1,  3,  6, 10, 16, 23, 31],  # roughly log-spaced
}


def get_backbone(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model
    raise ValueError("Cannot find transformer backbone with `.layers`")


def update_num_layers(config, n):
    for key in ["num_hidden_layers", "n_layer", "num_layers", "n_layers"]:
        if hasattr(config, key):
            setattr(config, key, n)


def create_draft(source_layer_ids, output_dir):
    """Create an 8-layer draft model from the full model using given layer indices."""
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading full model on CPU...")
    full_model = AutoModelForCausalLM.from_pretrained(
        FULL_MODEL_DIR, torch_dtype=DTYPE, trust_remote_code=True, device_map=None)
    full_model.eval()
    full_backbone = get_backbone(full_model)
    total_layers = len(full_backbone.layers)

    assert len(source_layer_ids) == 8, "Need exactly 8 source layers"
    assert max(source_layer_ids) < total_layers, f"Layer indices must be < {total_layers}"

    print(f"Full layers: {total_layers}, Source layers: {source_layer_ids}")

    draft_model = copy.deepcopy(full_model)
    draft_backbone = get_backbone(draft_model)

    new_layers = nn.ModuleList([copy.deepcopy(full_backbone.layers[i]) for i in source_layer_ids])
    draft_backbone.layers = new_layers

    update_num_layers(draft_model.config, 8)
    if hasattr(draft_backbone, "config"):
        update_num_layers(draft_backbone.config, 8)

    draft_model.config._name_or_path = output_dir
    draft_model.config.use_cache = False
    if hasattr(draft_backbone, "config"):
        draft_backbone.config.use_cache = False

    print(f"Saving draft to: {output_dir}")
    draft_model.save_pretrained(output_dir)
    # Copy tokenizer from full model
    tokenizer = AutoTokenizer.from_pretrained(FULL_MODEL_DIR, trust_remote_code=True, use_fast=False)
    tokenizer.save_pretrained(output_dir)
    # Also copy modeling code
    for fname in ["modeling_llama_moe_hf.py", "configuration_llama_moe.py"]:
        src = os.path.join(FULL_MODEL_DIR, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(output_dir, fname))

    print(f"Done: {output_dir} ({len(draft_backbone.layers)} layers)")
    del full_model, draft_model


def main():
    for strategy_name, layer_ids in STRATEGIES.items():
        output_dir = os.path.join(OUTPUT_BASE, f"LlamaMoE-draft-8-{strategy_name}")
        if os.path.exists(output_dir):
            print(f"\n=== {strategy_name}: already exists at {output_dir}, skipping ===")
            continue
        print(f"\n=== Generating: {strategy_name} {layer_ids} ===")
        create_draft(layer_ids, output_dir)


if __name__ == "__main__":
    main()
