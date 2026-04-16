import os
import sys
import json
import time
import shutil
import gc
from pathlib import Path
from collections import deque

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download
from peft import LoraConfig, get_peft_model

os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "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")
os.environ["WANDB_DISABLED"] = "true"

sys.path.insert(0, str(Path(__file__).parent))
from dataset import KannadaTTSDataset, collate_fn, create_train_val_split

DATA_ROOT = Path("/workspace/dhvani/kannada_tts/data")
CHECKPOINT_DIR = Path("/workspace/dhvani/kannada_tts/checkpoints")
METADATA_PATH = DATA_ROOT / "metadata.jsonl"
LOSS_LOG_PATH = CHECKPOINT_DIR / "loss_log.jsonl"

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LEARNING_RATE = 7.5e-5
WARMUP_STEPS = 100
BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 8
MAX_GRAD_NORM = 1.0
MAX_STEPS = 100
SAVE_EVERY = 500
VAL_EVERY = 250
LOG_EVERY = 10
MAX_CHECKPOINTS = 3

LORA_TARGET_MODULES = ["to_q", "to_k", "to_v", "to_out.0", "ff.ff.0.0", "ff.ff.2"]


def load_cfm_model(device):
    from f5_tts.model import DiT, CFM
    from f5_tts.model.utils import get_tokenizer

    vocab_path = hf_hub_download("ai4bharat/IndicF5", "checkpoints/vocab.txt")
    vocab_char_map, vocab_size = get_tokenizer(vocab_path, "custom")

    cfm_model = CFM(
        transformer=DiT(
            dim=1024, depth=22, heads=16, ff_mult=2,
            text_dim=512, conv_layers=4, text_num_embeds=vocab_size, mel_dim=100,
        ),
        mel_spec_kwargs=dict(
            n_fft=1024, hop_length=256, win_length=1024,
            n_mel_channels=100, target_sample_rate=24000, mel_spec_type="vocos",
        ),
        vocab_char_map=vocab_char_map,
    )

    safetensors_path = hf_hub_download("ai4bharat/IndicF5", "model.safetensors")
    full_state_dict = load_file(safetensors_path, device="cpu")

    ema_keys = {
        k.replace("ema_model._orig_mod.", ""): v
        for k, v in full_state_dict.items()
        if k.startswith("ema_model._orig_mod.")
    }

    load_result = cfm_model.load_state_dict(ema_keys, strict=False)
    print(f"Model loaded — missing: {len(load_result.missing_keys)}, unexpected: {len(load_result.unexpected_keys)}")

    expected_missing = {"mel_spec.dummy"}
    actual_missing = set(load_result.missing_keys) - expected_missing
    if actual_missing:
        print(f"WARNING unexpected missing keys: {actual_missing}")

    del full_state_dict, ema_keys
    gc.collect()

    cfm_model = cfm_model.to(device)
    return cfm_model


def apply_lora(cfm_model):
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
    )

    cfm_model.transformer = get_peft_model(cfm_model.transformer, lora_config)

    total_params = sum(p.numel() for p in cfm_model.parameters())
    trainable_params = sum(p.numel() for p in cfm_model.parameters() if p.requires_grad)

    print(f"Total params: {total_params:,}")
    print(f"Trainable params: {trainable_params:,}")
    print(f"Trainable %: {100 * trainable_params / total_params:.2f}%")

    return cfm_model, trainable_params, total_params


def get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps):
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + __import__("math").cos(__import__("math").pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def save_lora_checkpoint(cfm_model, step, checkpoint_dir, max_keep=MAX_CHECKPOINTS):
    save_path = checkpoint_dir / f"lora_step_{step}"
    save_path.mkdir(parents=True, exist_ok=True)

    cfm_model.transformer.save_pretrained(str(save_path))

    existing = sorted(
        [d for d in checkpoint_dir.glob("lora_step_*") if d.is_dir()],
        key=lambda p: int(p.name.split("_")[-1]),
    )
    while len(existing) > max_keep:
        oldest = existing.pop(0)
        shutil.rmtree(oldest)
        print(f"  Deleted old checkpoint: {oldest.name}")


def validate(cfm_model, val_loader, device):
    cfm_model.eval()
    total_loss = 0.0
    count = 0
    with torch.no_grad():
        for batch in val_loader:
            mel_spec = batch["mel"].permute(0, 2, 1).to(device)
            mel_lengths = batch["mel_lengths"].to(device)
            text_inputs = batch["text"]

            loss, _, _ = cfm_model(mel_spec, text=text_inputs, lens=mel_lengths)
            total_loss += loss.item()
            count += 1
            if count >= 10:
                break
    cfm_model.train()
    return total_loss / max(count, 1)


def train(max_steps=MAX_STEPS):
    device = torch.device("cuda")
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60, flush=True)
    print("PART 3: LoRA FINE-TUNE DRY RUN", flush=True)
    print("=" * 60, flush=True)

    print("\n[1/4] Loading CFM model...", flush=True)
    cfm_model = load_cfm_model(device)
    print(f"VRAM after model load: {torch.cuda.memory_allocated()/1024**3:.2f} GB", flush=True)

    print("\n[2/4] Applying LoRA...", flush=True)
    cfm_model, trainable_params, total_params = apply_lora(cfm_model)
    print(f"VRAM after LoRA: {torch.cuda.memory_allocated()/1024**3:.2f} GB", flush=True)

    print("\n[3/4] Setting up dataset and optimizer...", flush=True)

    train_samples, val_samples = create_train_val_split(str(METADATA_PATH), val_fraction=0.1)
    print(f"Train samples: {len(train_samples)}, Val samples: {len(val_samples)}")

    train_meta_path = DATA_ROOT / "train_split.jsonl"
    val_meta_path = DATA_ROOT / "val_split.jsonl"
    with open(train_meta_path, "w") as f:
        for s in train_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    with open(val_meta_path, "w") as f:
        for s in val_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    train_dataset = KannadaTTSDataset(str(train_meta_path), str(DATA_ROOT))
    val_dataset = KannadaTTSDataset(str(val_meta_path), str(DATA_ROOT))

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=1,
        pin_memory=True,
    )

    import bitsandbytes as bnb
    optimizer = bnb.optim.AdamW8bit(
        [p for p in cfm_model.parameters() if p.requires_grad],
        lr=LEARNING_RATE,
    )

    total_training_steps = max_steps
    scheduler = get_cosine_schedule_with_warmup(optimizer, WARMUP_STEPS, total_training_steps)

    print(f"Optimizer: AdamW8bit, LR: {LEARNING_RATE}")
    print(f"Batch size: {BATCH_SIZE}, Grad accum: {GRAD_ACCUM_STEPS}, Effective BS: {BATCH_SIZE * GRAD_ACCUM_STEPS}")
    print(f"Max steps: {max_steps}")

    print(f"\n[4/4] Starting training for {max_steps} steps...", flush=True)
    cfm_model.train()

    global_step = 0
    accum_loss = 0.0
    accum_count = 0
    loss_history = []
    step_times = []
    loss_log_file = open(LOSS_LOG_PATH, "w")
    train_iter = iter(train_loader)
    step_start = time.time()

    while global_step < max_steps:
        optimizer.zero_grad()

        for accum_step in range(GRAD_ACCUM_STEPS):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)

            mel_spec = batch["mel"].permute(0, 2, 1).to(device)
            mel_lengths = batch["mel_lengths"].to(device)
            text_inputs = batch["text"]

            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                loss, _, _ = cfm_model(mel_spec, text=text_inputs, lens=mel_lengths)
                loss = loss / GRAD_ACCUM_STEPS

            loss.backward()
            accum_loss += loss.item() * GRAD_ACCUM_STEPS
            accum_count += 1

        torch.nn.utils.clip_grad_norm_(
            [p for p in cfm_model.parameters() if p.requires_grad],
            MAX_GRAD_NORM,
        )

        optimizer.step()
        scheduler.step()

        global_step += 1
        step_time = time.time() - step_start
        step_times.append(step_time)
        step_start = time.time()

        avg_loss = accum_loss / accum_count
        loss_history.append(avg_loss)

        log_entry = {
            "step": global_step,
            "loss": round(avg_loss, 6),
            "lr": scheduler.get_last_lr()[0],
            "step_time": round(step_time, 2),
        }
        loss_log_file.write(json.dumps(log_entry) + "\n")
        loss_log_file.flush()

        accum_loss = 0.0
        accum_count = 0

        if global_step % LOG_EVERY == 0 or global_step == 1:
            vram = torch.cuda.memory_allocated() / 1024**3
            vram_peak = torch.cuda.max_memory_allocated() / 1024**3
            lr = scheduler.get_last_lr()[0]
            avg_step_time = sum(step_times[-LOG_EVERY:]) / len(step_times[-LOG_EVERY:])
            print(
                f"  Step {global_step:>4d}/{max_steps} | "
                f"Loss: {avg_loss:.4f} | LR: {lr:.2e} | "
                f"VRAM: {vram:.1f}/{vram_peak:.1f} GB | "
                f"Time: {avg_step_time:.1f}s/step",
                flush=True,
            )

        if global_step % SAVE_EVERY == 0:
            save_lora_checkpoint(cfm_model, global_step, CHECKPOINT_DIR)
            print(f"  Saved checkpoint at step {global_step}", flush=True)

        if global_step % VAL_EVERY == 0:
            val_loss = validate(cfm_model, val_loader, device)
            print(f"  Val loss at step {global_step}: {val_loss:.4f}", flush=True)

    loss_log_file.close()

    save_lora_checkpoint(cfm_model, global_step, CHECKPOINT_DIR)
    print(f"\nSaved final checkpoint at step {global_step}", flush=True)

    print(f"\n{'='*60}", flush=True)
    print("DRY RUN RESULTS", flush=True)
    print(f"{'='*60}", flush=True)

    start_losses = loss_history[:5]
    end_losses = loss_history[-5:]
    avg_start = sum(start_losses) / len(start_losses)
    avg_end = sum(end_losses) / len(end_losses)
    avg_step_time = sum(step_times) / len(step_times)

    print(f"Starting loss (steps 1-5): {avg_start:.4f}")
    print(f"Ending loss (steps {max_steps-4}-{max_steps}): {avg_end:.4f}")
    print(f"Loss decreasing: {'YES' if avg_end < avg_start else 'NO'}")
    print(f"Loss reduction: {((avg_start - avg_end) / avg_start * 100):.1f}%")
    print(f"VRAM peak: {torch.cuda.max_memory_allocated()/1024**3:.2f} GB")
    print(f"Avg time per step: {avg_step_time:.2f}s")
    print(f"Estimated time for 3000 steps: {avg_step_time * 3000 / 3600:.1f} hours")
    print(f"Total params: {total_params:,}")
    print(f"Trainable params: {trainable_params:,}")
    print(f"Trainable %: {100 * trainable_params / total_params:.2f}%")
    print(f"LoRA config: r={LORA_R}, alpha={LORA_ALPHA}, dropout={LORA_DROPOUT}")
    print(f"Target modules: {LORA_TARGET_MODULES}")
    print(f"Batch size: {BATCH_SIZE}, Grad accum: {GRAD_ACCUM_STEPS}")
    print(f"{'='*60}", flush=True)

    import subprocess
    disk_result = subprocess.run(["du", "-sh", str(CHECKPOINT_DIR)], capture_output=True, text=True)
    print(f"Checkpoint disk usage: {disk_result.stdout.strip()}", flush=True)
    disk_result = subprocess.run(["du", "-sh", "/workspace/dhvani/kannada_tts"], capture_output=True, text=True)
    print(f"Total project disk: {disk_result.stdout.strip()}", flush=True)

    return {
        "avg_start_loss": avg_start,
        "avg_end_loss": avg_end,
        "vram_peak_gb": torch.cuda.max_memory_allocated() / 1024**3,
        "avg_step_time": avg_step_time,
        "trainable_params": trainable_params,
        "total_params": total_params,
    }


if __name__ == "__main__":
    results = train(max_steps=MAX_STEPS)
