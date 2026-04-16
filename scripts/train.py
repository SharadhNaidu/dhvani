import os
import sys
import json
import math
import time
import shutil
import gc
import argparse
import subprocess
from pathlib import Path
from collections import deque

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download
from peft import LoraConfig, get_peft_model, PeftModel

os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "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")
os.environ["WANDB_DISABLED"] = "true"

sys.path.insert(0, str(Path(__file__).parent))
from dataset import KannadaTTSDataset, collate_fn, create_train_val_split

DATA_ROOT = Path("/workspace/dhvani/kannada_tts/data")
CHECKPOINT_DIR = Path("/workspace/dhvani/kannada_tts/checkpoints")
METADATA_PATH = DATA_ROOT / "metadata.jsonl"
METRICS_PATH = CHECKPOINT_DIR / "training_metrics.jsonl"

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LEARNING_RATE = 7.5e-5
WARMUP_STEPS = 100
BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 8
MAX_GRAD_NORM = 1.0
VAL_EVERY = 500
LOG_EVERY = 25
VAL_BATCH_LIMIT = 50
EARLY_STOP_PATIENCE = 1000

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
    print(f"Base model loaded — missing: {len(load_result.missing_keys)}, unexpected: {len(load_result.unexpected_keys)}")

    del full_state_dict, ema_keys
    gc.collect()

    cfm_model = cfm_model.to(device)
    return cfm_model


def apply_fresh_lora(cfm_model):
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
    )
    cfm_model.transformer = get_peft_model(cfm_model.transformer, lora_config)
    return cfm_model


def apply_saved_lora(cfm_model, checkpoint_path):
    cfm_model.transformer = PeftModel.from_pretrained(
        cfm_model.transformer,
        str(checkpoint_path),
        is_trainable=True,
    )
    return cfm_model


def get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps):
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def validate(cfm_model, val_loader, device, max_batches=VAL_BATCH_LIMIT):
    cfm_model.eval()
    total_loss = 0.0
    count = 0
    with torch.no_grad():
        for batch in val_loader:
            mel_spec = batch["mel"].permute(0, 2, 1).to(device)
            mel_lengths = batch["mel_lengths"].to(device)
            text_inputs = batch["text"]
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                loss, _, _ = cfm_model(mel_spec, text=text_inputs, lens=mel_lengths)
            total_loss += loss.item()
            count += 1
            if count >= max_batches:
                break
    cfm_model.train()
    return total_loss / max(count, 1)


def find_latest_checkpoint(checkpoint_dir):
    candidates = sorted(
        [d for d in checkpoint_dir.glob("chunk_step_*") if d.is_dir()],
        key=lambda p: int(p.name.split("_")[-1]),
    )
    if not candidates:
        return None
    return candidates[-1]


def load_training_state(checkpoint_path):
    state_path = checkpoint_path / "training_state.json"
    if state_path.exists():
        with open(state_path) as f:
            return json.load(f)
    return None


def save_training_state(checkpoint_dir, step, state_data):
    save_path = checkpoint_dir / f"chunk_step_{step}"
    save_path.mkdir(parents=True, exist_ok=True)
    return save_path, state_data


def cleanup_old_checkpoints(checkpoint_dir, keep_step, best_step=None):
    existing = sorted(
        [d for d in checkpoint_dir.glob("chunk_step_*") if d.is_dir()],
        key=lambda p: int(p.name.split("_")[-1]),
    )
    keep = {keep_step}
    if best_step is not None:
        keep.add(best_step)

    for ckpt in existing:
        ckpt_step = int(ckpt.name.split("_")[-1])
        if ckpt_step not in keep:
            shutil.rmtree(ckpt)
            print(f"  Cleaned up old checkpoint: {ckpt.name}", flush=True)


def get_disk_mb():
    r = subprocess.run(["du", "-sm", "/workspace/dhvani/kannada_tts"], capture_output=True, text=True)
    try:
        return int(r.stdout.strip().split()[0])
    except (ValueError, IndexError):
        return 0


def train_chunk(start_step, num_steps, total_steps, checkpoint_dir):
    device = torch.device("cuda")
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    chunk_start_time = time.time()
    end_step = start_step + num_steps

    print(f"\n{'='*60}", flush=True)
    print(f"TRAINING CHUNK: steps {start_step} -> {end_step} (of {total_steps})", flush=True)
    print(f"{'='*60}", flush=True)

    disk_mb = get_disk_mb()
    print(f"Disk usage: {disk_mb} MB (limit: 30000 MB)", flush=True)
    if disk_mb > 28000:
        print("ERROR: Disk usage too high, aborting", flush=True)
        return False

    print("Loading base model...", flush=True)
    cfm_model = load_cfm_model(device)

    prev_state = None
    if start_step > 0:
        latest_ckpt = find_latest_checkpoint(checkpoint_dir)
        if latest_ckpt is None:
            print(f"ERROR: No checkpoint found for resume at step {start_step}", flush=True)
            return False
        prev_state = load_training_state(latest_ckpt)
        if prev_state is None:
            print(f"ERROR: No training_state.json in {latest_ckpt}", flush=True)
            return False
        actual_step = prev_state["current_step"]
        print(f"Resuming from checkpoint at step {actual_step} ({latest_ckpt.name})", flush=True)
        cfm_model = apply_saved_lora(cfm_model, latest_ckpt)
    else:
        print("Applying fresh LoRA...", flush=True)
        cfm_model = apply_fresh_lora(cfm_model)

    trainable_params = sum(p.numel() for p in cfm_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in cfm_model.parameters())
    print(f"Trainable params: {trainable_params:,} / {total_params:,}", flush=True)
    print(f"VRAM after load: {torch.cuda.memory_allocated()/1024**3:.2f} GB", flush=True)

    train_samples, val_samples = create_train_val_split(str(METADATA_PATH), val_fraction=0.1)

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
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        collate_fn=collate_fn, num_workers=2, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        collate_fn=collate_fn, num_workers=1, pin_memory=True,
    )

    import bitsandbytes as bnb
    optimizer = bnb.optim.AdamW8bit(
        [p for p in cfm_model.parameters() if p.requires_grad],
        lr=LEARNING_RATE,
    )

    scheduler = get_cosine_schedule_with_warmup(optimizer, WARMUP_STEPS, total_steps)

    if start_step > 0 and prev_state is not None:
        opt_path = find_latest_checkpoint(checkpoint_dir) / "optimizer.pt"
        if opt_path.exists():
            optimizer.load_state_dict(torch.load(str(opt_path), map_location=device))
            print(f"Loaded optimizer state", flush=True)

        for _ in range(start_step):
            scheduler.step()
        print(f"Advanced scheduler to step {start_step}, LR={scheduler.get_last_lr()[0]:.6f}", flush=True)

    loss_history = prev_state.get("loss_history", []) if prev_state else []
    _bvl = prev_state.get("best_val_loss", None) if prev_state else None
    best_val_loss = _bvl if _bvl is not None else float("inf")
    best_val_step = prev_state.get("best_val_step", 0) if prev_state else 0
    val_losses = prev_state.get("val_losses", {}) if prev_state else {}
    steps_since_val_improve = prev_state.get("steps_since_val_improve", 0) if prev_state else 0

    effective_bs = BATCH_SIZE * GRAD_ACCUM_STEPS
    print(f"Config: BS={BATCH_SIZE}, accum={GRAD_ACCUM_STEPS}, eff_BS={effective_bs}, LR={LEARNING_RATE}", flush=True)

    cfm_model.train()
    torch.cuda.reset_peak_memory_stats()

    global_step = start_step
    recent_losses = deque(maxlen=50)
    chunk_losses = []
    train_iter = iter(train_loader)
    step_start = time.time()

    metrics_file = open(METRICS_PATH, "a")

    while global_step < end_step:
        optimizer.zero_grad()

        for _ in range(GRAD_ACCUM_STEPS):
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

        step_loss = 0.0
        for _ in range(1):
            step_loss = sum(l for l in chunk_losses[-1:]) if chunk_losses else 0.0
            break

        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for p in cfm_model.parameters() if p.requires_grad],
            MAX_GRAD_NORM,
        )

        if torch.isnan(grad_norm):
            print(f"\nNaN gradient at step {global_step + 1}, stopping chunk", flush=True)
            metrics_file.close()
            return False

        optimizer.step()
        scheduler.step()

        global_step += 1
        step_time = time.time() - step_start
        step_start = time.time()

        current_loss = loss.item() * GRAD_ACCUM_STEPS
        recent_losses.append(current_loss)
        chunk_losses.append(current_loss)
        loss_history.append(current_loss)

        running_avg = sum(recent_losses) / len(recent_losses)

        log_entry = {
            "step": global_step,
            "train_loss": round(current_loss, 6),
            "running_avg": round(running_avg, 6),
            "lr": scheduler.get_last_lr()[0],
            "step_time": round(step_time, 2),
        }

        do_val = (global_step % VAL_EVERY == 0)
        if do_val:
            val_loss = validate(cfm_model, val_loader, device)
            val_losses[str(global_step)] = val_loss
            log_entry["val_loss"] = round(val_loss, 6)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_step = global_step
                steps_since_val_improve = 0
                print(f"  *** New best val_loss: {val_loss:.4f} at step {global_step} ***", flush=True)
            else:
                steps_since_val_improve += VAL_EVERY

        metrics_file.write(json.dumps(log_entry) + "\n")
        metrics_file.flush()

        if global_step % LOG_EVERY == 0 or global_step == start_step + 1:
            elapsed = time.time() - chunk_start_time
            vram = torch.cuda.memory_allocated() / 1024**3
            lr = scheduler.get_last_lr()[0]
            last_val_str = "-.----"
            for vs in sorted(val_losses.keys(), key=int, reverse=True):
                if int(vs) <= global_step:
                    last_val_str = f"{val_losses[vs]:.4f}"
                    break
            print(
                f"  [{global_step:>4d}/{total_steps}] "
                f"train_loss={running_avg:.4f} val_loss={last_val_str} "
                f"lr={lr:.6f} vram={vram:.1f}GB "
                f"elapsed={elapsed:.0f}s",
                flush=True,
            )

        if steps_since_val_improve >= EARLY_STOP_PATIENCE and global_step >= WARMUP_STEPS + EARLY_STOP_PATIENCE:
            print(f"\nEARLY STOPPING at step {global_step}: no val improvement for {EARLY_STOP_PATIENCE} steps", flush=True)
            break

    metrics_file.close()

    save_path = checkpoint_dir / f"chunk_step_{global_step}"
    save_path.mkdir(parents=True, exist_ok=True)

    cfm_model.transformer.save_pretrained(str(save_path))

    torch.save(optimizer.state_dict(), str(save_path / "optimizer.pt"))

    state_data = {
        "current_step": global_step,
        "total_steps": total_steps,
        "loss_history": loss_history,
        "best_val_loss": best_val_loss if best_val_loss != float("inf") else None,
        "best_val_step": best_val_step,
        "val_losses": val_losses,
        "steps_since_val_improve": steps_since_val_improve,
        "batch_size": BATCH_SIZE,
        "grad_accum_steps": GRAD_ACCUM_STEPS,
        "learning_rate": LEARNING_RATE,
        "trainable_params": trainable_params,
        "total_params": total_params,
    }
    with open(save_path / "training_state.json", "w") as f:
        json.dump(state_data, f, indent=2)

    print(f"\nCheckpoint saved: {save_path.name}", flush=True)

    cleanup_old_checkpoints(checkpoint_dir, global_step, best_val_step)

    chunk_time = time.time() - chunk_start_time
    chunk_avg_loss = sum(chunk_losses) / len(chunk_losses) if chunk_losses else 0
    vram_peak = torch.cuda.max_memory_allocated() / 1024**3

    print(f"\n--- Chunk Summary ---", flush=True)
    print(f"Steps: {start_step} -> {global_step}", flush=True)
    print(f"Chunk avg loss: {chunk_avg_loss:.4f}", flush=True)
    print(f"Running avg loss: {running_avg:.4f}", flush=True)
    if best_val_loss is not None and best_val_loss != float("inf"):
        print(f"Best val loss: {best_val_loss:.4f} at step {best_val_step}", flush=True)
    else:
        print("Best val loss: not yet computed", flush=True)
    print(f"LR: {scheduler.get_last_lr()[0]:.6f}", flush=True)
    print(f"VRAM peak: {vram_peak:.2f} GB", flush=True)
    print(f"Chunk time: {chunk_time:.0f}s ({chunk_time/60:.1f}m)", flush=True)
    print(f"Avg time/step: {chunk_time/len(chunk_losses):.2f}s" if chunk_losses else "", flush=True)
    print(f"Disk: {get_disk_mb()} MB", flush=True)
    print(f"Early stopped: {steps_since_val_improve >= EARLY_STOP_PATIENCE}", flush=True)
    print(f"--- End Chunk ---", flush=True)

    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start_step", type=int, default=0)
    parser.add_argument("--num_steps", type=int, default=200)
    parser.add_argument("--total_steps", type=int, default=3500)
    parser.add_argument("--checkpoint_dir", type=str, default=str(CHECKPOINT_DIR))
    args = parser.parse_args()

    success = train_chunk(args.start_step, args.num_steps, args.total_steps, args.checkpoint_dir)
    sys.exit(0 if success else 1)
