import os
from datasets import load_dataset, concatenate_datasets
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.utils import dispatch_for_generation

MODEL_ID = "Qwen/Qwen3-Next-80B-A3B-Thinking"

# NVFP4 cannot run on CPU. Forbid CPU offload in Accelerate dispatch.
os.environ.setdefault("LLM_COMPRESSOR_NO_CPU_OFFLOAD", "true")

# Load model.
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype="auto")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)


DATASET_ID = "nvidia/Llama-Nemotron-Post-Training-Dataset"
DATASET_CONFIG = "SFT"

# Select number of samples
NUM_CALIBRATION_SAMPLES = 200
MAX_SEQUENCE_LENGTH = 2048

# Load dataset and preprocess.
# Use equal-weighted mix of available categories for broad coverage.
# Categories available: ['code', 'math', 'science', 'chat', 'safety']
SPLITS = ["chat", "science", "code", "math"]
base = NUM_CALIBRATION_SAMPLES // len(SPLITS)
remainder = NUM_CALIBRATION_SAMPLES % len(SPLITS)
allocs = [base + (1 if i < remainder else 0) for i in range(len(SPLITS))]
parts = []
for i, s in enumerate(SPLITS):
    n = allocs[i]
    parts.append(load_dataset(DATASET_ID, DATASET_CONFIG, split=f"{s}[:{n}]"))
ds = concatenate_datasets(parts).shuffle(seed=42)


def preprocess(example):
    # Prefer chat messages if present
    messages = example.get("messages")
    if isinstance(messages, (list, tuple)) and len(messages) > 0:
        try:
            return {
                "text": tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                )
            }
        except Exception:
            pass

    # Handle common "conversations" schema variants
    conversations = example.get("conversations") or example.get("conversation")
    if isinstance(conversations, (list, tuple)) and len(conversations) > 0:
        converted = []
        for turn in conversations:
            if not isinstance(turn, dict):
                continue
            role = (
                (turn.get("role") or turn.get("from") or "user").strip().lower()
            )
            if role in ("human", "user"):
                role = "user"
            elif role in ("assistant", "gpt", "model"):
                role = "assistant"
            elif role not in ("user", "assistant", "system"):
                role = "user"
            content = (
                turn.get("content")
                or turn.get("value")
                or turn.get("text")
                or ""
            )
            converted.append({"role": role, "content": content})
        if converted:
            try:
                return {
                    "text": tokenizer.apply_chat_template(
                        converted, tokenize=False
                    )
                }
            except Exception:
                pass

    # Prompt/response style
    def pick(*keys):
        for k in keys:
            v = example.get(k)
            if isinstance(v, str) and v.strip():
                return v
        return None

    prompt = pick("prompt", "instruction", "question", "query", "input")
    answer = pick("response", "output", "completion", "answer", "text")
    if prompt and answer:
        return {"text": f"{prompt}\n{answer}"}

    # Single-field text fallbacks
    text = pick("text", "content", "code", "body")
    if text:
        return {"text": text}

    # Last resort: join all string-like fields
    strings = [str(v) for v in example.values() if isinstance(v, str) and v.strip()]
    return {"text": "\n".join(strings) if strings else ""}


ds = ds.map(preprocess)


# Tokenize inputs.
def tokenize(sample):
    return tokenizer(
        sample["text"],
        padding=False,
        max_length=MAX_SEQUENCE_LENGTH,
        truncation=True,
        add_special_tokens=False,
    )


# Drop empty texts if any crept in
def non_empty(ex):
    t = ex.get("text")
    return isinstance(t, str) and len(t.strip()) > 0

ds = ds.filter(non_empty)

ds = ds.map(tokenize, remove_columns=ds.column_names)

# Configure the quantization algorithm and scheme.
# In this case, we:
#   * quantize the weights to fp4 with per group 16 via ptq
#   * calibrate a global_scale for activations, which will be used to
#       quantize activations to fp4 on the fly
recipe = QuantizationModifier(
    targets="Linear",
    scheme="NVFP4",
    ignore=[
        "lm_head",
        "re:.*mlp.gate$",
        "re:.*mlp.shared_expert_gate$",
    ],
)

# Apply quantization.
# We see `calibrate_moe_context` to True to update all `Qwen3MoeSparseMoeBlock`
# during calibration.
# Feel free to update the definition under
# llm-compressor/src/llmcompressor/modeling/qwen3_moe.py` to play around with
# this behaviour and evaluate its impact on quantization performance
oneshot(
    model=model,
    dataset=ds,
    recipe=recipe,
    max_seq_length=MAX_SEQUENCE_LENGTH,
    num_calibration_samples=NUM_CALIBRATION_SAMPLES,
    calibrate_moe_context=True,
    pipeline="sequential",
    output_dir=MODEL_ID.rstrip("/").split("/")[-1] + "-NVFP4",
)

# Safety pass: enforce equal global scales for Qwen3-Next MoE (gate_up vs down)
def _unify_qwen3next_moe_scales(m):
    updated = 0
    for _, mod in m.named_modules():
        gate_up = getattr(mod, "gate_up_proj", None)
        down = getattr(mod, "down_proj", None)
        if gate_up is None or down is None:
            continue
        try:
            g1 = getattr(gate_up, "weight_global_scale", None)
            g3 = getattr(down, "weight_global_scale", None)
            if g1 is None or g3 is None:
                continue
            import torch
            with torch.no_grad():
                # Use the minimum for stability; shapes are [1] params
                val = torch.min(torch.cat((g1.data.reshape(1), g3.data.reshape(1))))
                g1.copy_(val)
                g3.copy_(val)
                updated += 1
        except Exception:
            pass
    return updated

try:
    _cnt = _unify_qwen3next_moe_scales(model)
    if _cnt:
        print(f"Post-quant fix: unified MoE gate_up/down global scales in {_cnt} modules")
except Exception as _e:
    print("Post-quant MoE scale unification skipped:", _e)


print("\n\n")
print("========== SAMPLE GENERATION ==============")
dispatch_for_generation(model)
print("Device map:", getattr(model, "hf_device_map", None))
if os.environ.get("LLM_COMPRESSOR_DEBUG_GEN", "0") in {"1", "true", "True"}:
    import torch
    print("CUDA available:", torch.cuda.is_available(), "count:", torch.cuda.device_count())
    try:
        devices = {}
        for n, p in model.named_parameters():
            devices[p.device] = devices.get(p.device, 0) + p.numel()
        print("Parameter devices (sample):", list(devices.items())[:5])
    except Exception:
        pass
    if not any(p.device.type == "cuda" for p in model.parameters(recurse=True)):
        raise RuntimeError(
            "Model parameters not on CUDA after dispatch_for_generation. "
            "Check device map and ensure GPUs are visible."
        )
first_dev = None
try:
    first_dev = next((p.device for p in model.parameters() if p.device.type != "meta"), None)
except Exception:
    pass
input_ids = tokenizer("Hello my name is", return_tensors="pt").input_ids
if first_dev is not None:
    input_ids = input_ids.to(first_dev)
output = model.generate(input_ids, max_new_tokens=100)
print(tokenizer.decode(output[0]))
print("==========================================\n\n")


# Save to disk in compressed-tensors format.
SAVE_DIR = MODEL_ID.rstrip("/").split("/")[-1] + "-NVFP4"
model.save_pretrained(SAVE_DIR, save_compressed=True)
tokenizer.save_pretrained(SAVE_DIR)
