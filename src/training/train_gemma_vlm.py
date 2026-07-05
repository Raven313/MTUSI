#!/usr/bin/env python3
"""
Fixed local Gemma VLM LoRA trainer with reserved target-token budget.

Drop-in replacement for:
    src/training/train_gemma_vlm.py

This version fixes the failure mode:
    prompt_len=max_length, valid_label_tokens=0

Instead of tokenizing "prompt + target" and letting truncation remove the target,
it tokenizes prompt and target separately:
    prompt_budget = max_length - target_max_tokens
    target_budget = target_max_tokens

Then it concatenates:
    [prompt tokens][:prompt_budget] + [target tokens][:target_budget]

Labels are:
    -100 for prompt tokens
    target token ids for target tokens
    -100 for padding

This guarantees that every sample keeps trainable target tokens unless the target
itself is empty.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoProcessor, get_linear_schedule_with_warmup

try:
    from transformers import AutoModelForImageTextToText
except Exception:
    AutoModelForImageTextToText = None

try:
    from transformers import AutoModelForCausalLM
except Exception:
    AutoModelForCausalLM = None


def load_yaml(path: str | Path) -> Dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def now_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def resolve_device(cfg: Dict[str, Any]) -> torch.device:
    requested = str(cfg.get("device", "auto")).lower()
    if requested == "mps":
        return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    if requested == "cuda":
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    if requested == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def torch_dtype_from_cfg(cfg: Dict[str, Any], device: Optional[torch.device] = None) -> torch.dtype:
    # Gemma fp16 loss on MPS often becomes NaN on the first forward pass.
    # Use fp32 on Apple Silicon by default; allow explicit override only if needed.
    if device is not None and device.type == "mps" and not bool(cfg.get("allow_mps_fp16", False)):
        print("[gemma] forcing torch.float32 on MPS to avoid fp16 NaN loss")
        return torch.float32
    if bool(cfg.get("bf16", False)):
        return torch.bfloat16
    if bool(cfg.get("fp16", False)):
        return torch.float16
    return torch.float32


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def as_text(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    return json.dumps(x, ensure_ascii=False)


def extract_text_from_message_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(as_text(item.get("text")))
                elif "text" in item:
                    parts.append(as_text(item.get("text")))
            else:
                parts.append(as_text(item))
        return "\n".join([p for p in parts if p])
    return as_text(content)


def get_prompt_response(row: Dict[str, Any]) -> Tuple[str, str]:
    prompt = (
        row.get("prompt")
        or row.get("input")
        or row.get("instruction")
        or row.get("user")
        or row.get("question")
    )
    response = (
        row.get("response")
        or row.get("target")
        or row.get("output")
        or row.get("completion")
        or row.get("answer")
        or row.get("assistant")
    )

    messages = row.get("messages")
    if (prompt is None or response is None) and isinstance(messages, list):
        user_parts: List[str] = []
        assistant_parts: List[str] = []
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            content = extract_text_from_message_content(msg.get("content"))
            if role in {"system", "user"}:
                user_parts.append(content)
            elif role == "assistant":
                assistant_parts.append(content)
        if prompt is None and user_parts:
            prompt = "\n\n".join([p for p in user_parts if p])
        if response is None and assistant_parts:
            response = "\n\n".join([p for p in assistant_parts if p])

    request = row.get("request")
    if prompt is None and isinstance(request, list):
        parts = []
        for msg in request:
            if isinstance(msg, dict):
                parts.append(as_text(msg.get("text") or msg.get("content")))
        prompt = "\n\n".join([p for p in parts if p])

    if prompt is None and ("ocr_blocks" in row or "blocks" in row):
        blocks = row.get("ocr_blocks") or row.get("blocks")
        prompt = (
            "Extract question-answer fields from the document image and OCR blocks. "
            "Return only valid JSON.\n\nOCR blocks:\n"
            + json.dumps(blocks, ensure_ascii=False)
        )

    if response is None and "fields" in row:
        response = {"fields": row["fields"]}

    prompt_s = as_text(prompt).strip()
    response_s = as_text(response).strip()

    if not prompt_s:
        raise ValueError(f"Cannot find prompt/input text in row keys={list(row.keys())}")
    if not response_s:
        raise ValueError(f"Cannot find response/target text in row keys={list(row.keys())}")

    return prompt_s, response_s


def get_image_path(row: Dict[str, Any], dataset_path: Path) -> Optional[Path]:
    candidates = [
        row.get("image_path"),
        row.get("image"),
        row.get("document_image"),
        row.get("file_name"),
        row.get("filename"),
    ]
    for c in candidates:
        if not c:
            continue
        if isinstance(c, dict):
            c = c.get("path") or c.get("file_name")
        if not c:
            continue
        p = Path(str(c))
        search_roots = [
            Path.cwd(),
            dataset_path.parent,
            Path("data/processed"),
            Path("data/raw/FUNSD"),
        ]
        if p.is_absolute() and p.exists():
            return p
        for root in search_roots:
            q = root / p
            if q.exists():
                return q
    return None


def open_image(path: Optional[Path]) -> Optional[Image.Image]:
    if path is None:
        return None
    return Image.open(path).convert("RGB")


def build_prompt_text(processor: Any, prompt: str, image_present: bool) -> str:
    system = (
        "You are a document understanding model. "
        "Extract form fields from the document image and OCR text. "
        "Return only valid JSON."
    )
    try:
        content = []
        if image_present:
            content.append({"type": "image"})
        content.append({"type": "text", "text": prompt})
        messages_prompt = [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": content},
        ]
        return processor.apply_chat_template(
            messages_prompt,
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        image_token = getattr(processor, "image_token", None)
        if image_token is None and hasattr(processor, "tokenizer"):
            image_token = getattr(processor.tokenizer, "image_token", None)
        if image_token is None:
            image_token = "<image>"
        return (
            f"{system}\n\n"
            f"{image_token if image_present else ''}\n"
            f"User:\n{prompt}\n\nAssistant:\n"
        )


def get_tokenizer(processor: Any) -> Any:
    tok = getattr(processor, "tokenizer", None)
    if tok is None:
        raise RuntimeError("Processor has no tokenizer; cannot build separate target labels.")
    return tok


def pad_1d(x: torch.Tensor, length: int, value: int) -> torch.Tensor:
    if x.numel() >= length:
        return x[:length]
    pad = torch.full((length - x.numel(),), value, dtype=x.dtype)
    return torch.cat([x, pad], dim=0)


class GemmaVLMDataset(Dataset):
    def __init__(
        self,
        rows: List[Dict[str, Any]],
        processor: Any,
        dataset_path: Path,
        max_length: int,
        target_max_tokens: int = 512,
        debug_first: bool = False,
        use_images: bool = False,
    ):
        self.rows = rows
        self.processor = processor
        self.use_images = bool(use_images)
        self.tokenizer = get_tokenizer(processor)
        self.dataset_path = dataset_path
        self.max_length = int(max_length)
        self.target_max_tokens = int(target_max_tokens)
        self.debug_first = debug_first

        if self.target_max_tokens <= 0:
            raise ValueError("target_max_tokens must be > 0")
        if self.max_length <= self.target_max_tokens + 16:
            raise ValueError(
                f"max_length={self.max_length} is too small for target_max_tokens={self.target_max_tokens}. "
                "Increase max_length or reduce target_max_tokens."
            )

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def prompt_budget(self) -> int:
        return self.max_length - self.target_max_tokens

    def _encode_prompt(self, prompt_text: str, image: Optional[Image.Image]) -> Dict[str, torch.Tensor]:
        kwargs = dict(
            text=prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=self.prompt_budget,
            padding=False,
        )
        if image is not None:
            kwargs["images"] = image
        enc = self.processor(**kwargs)
        out = {}
        for k, v in enc.items():
            if isinstance(v, torch.Tensor) and v.ndim > 0 and v.shape[0] == 1:
                out[k] = v.squeeze(0)
            else:
                out[k] = v
        return out

    def _encode_target(self, target: str) -> Dict[str, torch.Tensor]:
        target_text = target
        # Add eos if possible, otherwise the model may not learn to stop.
        eos = getattr(self.tokenizer, "eos_token", None)
        if eos and not target_text.endswith(eos):
            target_text += eos

        enc = self.tokenizer(
            target_text,
            return_tensors="pt",
            truncation=True,
            max_length=self.target_max_tokens,
            padding=False,
            add_special_tokens=False,
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc.get("attention_mask", torch.ones_like(enc["input_ids"])).squeeze(0),
        }

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.rows[idx]
        prompt, target = get_prompt_response(row)
        image = None
        if self.use_images:
            image_path = get_image_path(row, self.dataset_path)
            image = open_image(image_path)

        prompt_text = build_prompt_text(self.processor, prompt=prompt, image_present=image is not None)
        prompt_enc = self._encode_prompt(prompt_text, image)
        target_enc = self._encode_target(target)

        prompt_ids = prompt_enc["input_ids"].long()
        prompt_attn = prompt_enc.get("attention_mask", torch.ones_like(prompt_ids)).long()
        target_ids = target_enc["input_ids"].long()
        target_attn = target_enc["attention_mask"].long()

        # Remove possible prompt padding, although we used padding=False.
        prompt_valid_len = int(prompt_attn.sum().item())
        prompt_ids = prompt_ids[:prompt_valid_len]
        prompt_attn = prompt_attn[:prompt_valid_len]

        target_valid_len = int(target_attn.sum().item())
        target_ids = target_ids[:target_valid_len]
        target_attn = target_attn[:target_valid_len]

        if target_valid_len == 0:
            raise RuntimeError(f"Target produced zero tokens. idx={idx}, target_preview={target[:300]!r}")

        input_ids = torch.cat([prompt_ids, target_ids], dim=0)
        attention_mask = torch.cat([prompt_attn, target_attn], dim=0)

        labels = torch.cat([
            torch.full_like(prompt_ids, -100),
            target_ids.clone(),
        ], dim=0)

        # Final safety truncation, should rarely trigger because prompt and target were budgeted separately.
        if input_ids.numel() > self.max_length:
            input_ids = input_ids[:self.max_length]
            attention_mask = attention_mask[:self.max_length]
            labels = labels[:self.max_length]

        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id or 0

        input_ids = pad_1d(input_ids, self.max_length, int(pad_id)).long()
        attention_mask = pad_1d(attention_mask, self.max_length, 0).long()
        labels = pad_1d(labels, self.max_length, -100).long()

        valid = int((labels != -100).sum().item())
        if valid == 0:
            raise RuntimeError(
                "Gemma sample has zero trainable label tokens after reserved-budget encoding. "
                f"idx={idx}, prompt_budget={self.prompt_budget}, target_budget={self.target_max_tokens}, "
                f"target_preview={target[:300]!r}"
            )

        out: Dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

        # Keep multimodal tensors from prompt encoding, e.g. pixel_values.
        for k, v in prompt_enc.items():
            if k in {"input_ids", "attention_mask"}:
                continue
            if isinstance(v, torch.Tensor):
                out[k] = v

        if self.debug_first and idx == 0:
            print("[debug] first prompt preview:", prompt_text[:500].replace("\n", "\\n"))
            print("[debug] first target preview:", target[:500].replace("\n", "\\n"))
            print(
                f"[debug] first sample prompt_tokens={prompt_valid_len} "
                f"target_tokens={target_valid_len} valid_label_tokens={valid}/{self.max_length} "
                f"prompt_budget={self.prompt_budget} target_budget={self.target_max_tokens}"
            )
        return out


def collate(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    keys = batch[0].keys()
    out: Dict[str, torch.Tensor] = {}
    for k in keys:
        vals = [b[k] for b in batch]
        if all(isinstance(v, torch.Tensor) for v in vals):
            try:
                out[k] = torch.stack(vals, dim=0)
            except RuntimeError:
                # Some processor extras may have variable shape. Ignore them if they cannot be batched.
                pass
    return out


def move_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def filter_rows(rows: List[Dict[str, Any]], split: str, max_samples: Optional[int]) -> List[Dict[str, Any]]:
    filtered = [r for r in rows if str(r.get("split", split)) == split]
    if not filtered:
        print(f"[gemma] no rows with split={split!r}; using all rows")
        filtered = rows
    if max_samples is not None:
        filtered = filtered[: int(max_samples)]
    return filtered


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    device = resolve_device(cfg)
    dtype = torch_dtype_from_cfg(cfg, device)

    print(f"[device] torch={torch.__version__} resolved_device={device}")
    if device.type == "mps":
        print("[device] Apple Silicon MPS backend enabled. PYTORCH_ENABLE_MPS_FALLBACK=1 is recommended.")
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    dataset_path = Path(cfg.get("llm_dataset", "data/processed/llm_dataset.jsonl"))
    rows_all = read_jsonl(dataset_path)
    rows = filter_rows(rows_all, str(cfg.get("train_split", "train")), cfg.get("max_samples"))
    print(f"[gemma] training rows: {len(rows)} split={cfg.get('train_split', 'train')}")
    if not rows:
        raise RuntimeError("No training rows found for Gemma.")

    base_model = str(cfg.get("base_model", "google/gemma-3-4b-it"))
    processor_model = str(cfg.get("processor_model", base_model))

    print(f"[gemma] loading processor: {processor_model}")
    processor = AutoProcessor.from_pretrained(processor_model)

    print(f"[gemma] loading model: {base_model}")
    model_cls = AutoModelForImageTextToText or AutoModelForCausalLM
    if model_cls is None:
        raise RuntimeError("Neither AutoModelForImageTextToText nor AutoModelForCausalLM is available.")

    model = model_cls.from_pretrained(
        base_model,
        dtype=dtype,
        low_cpu_mem_usage=bool(cfg.get("low_cpu_mem_usage", True)),
    )
    model.config.use_cache = False

    target_modules = cfg.get("target_modules") or [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    lora_cfg = LoraConfig(
        r=int(cfg.get("lora_r", 8)),
        lora_alpha=int(cfg.get("lora_alpha", 16)),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        target_modules=target_modules,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    model.to(device)
    model.train()

    max_length = int(cfg.get("max_length", 2048))
    target_max_tokens = int(cfg.get("target_max_tokens", cfg.get("response_max_length", 512)))
    use_images = bool(cfg.get("use_images", False))
    if not use_images:
        print("[gemma] use_images=false: training text/OCR-only LoRA to avoid MPS vision-tower OOM")
    else:
        print("[gemma] use_images=true: training with document images; may OOM on MPS")

    train_ds = GemmaVLMDataset(
        rows,
        processor,
        dataset_path=dataset_path,
        max_length=max_length,
        target_max_tokens=target_max_tokens,
        debug_first=True,
        use_images=use_images,
    )

    print("[gemma] running label sanity check on all selected samples")
    min_valid = 10**9
    for i in range(len(train_ds)):
        sample = train_ds[i]
        valid = int((sample["labels"] != -100).sum().item())
        min_valid = min(min_valid, valid)
        if valid <= 0:
            raise RuntimeError(f"Sample {i} has zero valid labels even after reserved target budget.")
    print(f"[gemma] label sanity OK. min valid label tokens among selected samples: {min_valid}")

    batch_size = int(cfg.get("per_device_train_batch_size", 1))
    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=0,
        pin_memory=False,
    )

    epochs = float(cfg.get("num_train_epochs", 1))
    grad_accum = int(cfg.get("gradient_accumulation_steps", 8))
    lr = float(cfg.get("learning_rate", 1e-4))
    if device.type == "mps" and lr > 2e-5:
        print(f"[gemma] lowering learning_rate on MPS from {lr:g} to 2e-5 for stability")
        lr = 2e-5
    max_steps = int(cfg.get("max_steps", -1))

    steps_per_epoch = math.ceil(len(loader) / grad_accum)
    total_optim_steps = int(math.ceil(epochs * steps_per_epoch))
    if max_steps and max_steps > 0:
        total_optim_steps = min(total_optim_steps, max_steps)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=float(cfg.get("weight_decay", 0.0)),
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(cfg.get("warmup_steps", 0)),
        num_training_steps=max(1, total_optim_steps),
    )

    print(
        "[gemma] start training "
        f"epochs={epochs} micro_batches={len(loader)} grad_accum={grad_accum} "
        f"optimizer_steps≈{total_optim_steps} max_length={max_length} "
        f"target_max_tokens={target_max_tokens}"
    )

    run_id = f"{now_id()}_{cfg.get('model_name', 'gemma_vlm_lora_fixed')}"
    run_dir = Path(cfg.get("runs_dir", "runs/gemma_vlm")) / run_id
    export_dir = Path(cfg.get("exports_dir", "exports/gemma_vlm"))
    run_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    history: List[Dict[str, Any]] = []
    optimizer.zero_grad(set_to_none=True)
    global_micro = 0
    global_step = 0
    start = time.time()

    total_micro = int(math.ceil(epochs * len(loader)))
    pbar = tqdm(total=total_micro, desc="gemma_vlm_lora_fixed")

    epoch_i = 0
    while epoch_i < int(math.ceil(epochs)):
        for batch in loader:
            if max_steps > 0 and global_step >= max_steps:
                break

            batch = move_to_device(batch, device)
            valid_tokens = int((batch["labels"] != -100).sum().item())
            if valid_tokens == 0:
                raise RuntimeError("Batch has zero valid label tokens. Refusing to continue.")

            # Safety: labels must be integer ids or -100, input ids must be in vocab range.
            if batch["input_ids"].dtype != torch.long or batch["labels"].dtype != torch.long:
                raise RuntimeError(f"Bad dtype: input_ids={batch['input_ids'].dtype}, labels={batch['labels'].dtype}")
            if int(batch["input_ids"].min().detach().cpu().item()) < 0:
                raise RuntimeError("input_ids contain negative token ids")
            vocab_size = int(getattr(model.config, "vocab_size", 0) or 0)
            if vocab_size > 0 and int(batch["input_ids"].max().detach().cpu().item()) >= vocab_size:
                raise RuntimeError(
                    f"input_ids contain token id >= vocab_size: "
                    f"max={int(batch['input_ids'].max().detach().cpu().item())}, vocab_size={vocab_size}"
                )

            outputs = model(**batch)
            loss = outputs.loss
            if loss is None:
                raise RuntimeError("Model returned loss=None. Check labels and model class.")
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss: {loss.detach().float().cpu().item()}. "
                    "On MPS this is usually fp16 instability. This trainer should force fp32; "
                    "if you manually enabled allow_mps_fp16, disable it."
                )

            (loss / grad_accum).backward()
            global_micro += 1

            if global_micro % grad_accum == 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    max_norm=float(cfg.get("max_grad_norm", 1.0)),
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                loss_v = float(loss.detach().float().cpu().item())
                grad_v = (
                    float(grad_norm.detach().float().cpu().item())
                    if isinstance(grad_norm, torch.Tensor)
                    else float(grad_norm)
                )
                lr_now = float(scheduler.get_last_lr()[0])
                elapsed = time.time() - start
                msg = {
                    "step": global_step,
                    "micro_step": global_micro,
                    "loss": round(loss_v, 6),
                    "grad_norm": round(grad_v, 6),
                    "learning_rate": lr_now,
                    "valid_label_tokens": valid_tokens,
                    "elapsed_sec": int(elapsed),
                }
                print(msg)
                history.append(msg)

            pbar.update(1)

        epoch_i += 1
        if max_steps > 0 and global_step >= max_steps:
            break

    pbar.close()

    print("[gemma] saving LoRA adapter")
    model.save_pretrained(run_dir)
    processor.save_pretrained(run_dir)

    valid_training = bool(history and history[-1]["loss"] > 0 and math.isfinite(history[-1]["loss"]))
    metrics = {
        "model_name": cfg.get("model_name", "gemma_vlm_lora_fixed"),
        "base_model": base_model,
        "run_dir": str(run_dir),
        "train_rows": len(rows),
        "epochs": epochs,
        "optimizer_steps": global_step,
        "micro_steps": global_micro,
        "last_loss": history[-1]["loss"] if history else None,
        "history": history,
        "valid_training": valid_training,
        "runtime_sec": int(time.time() - start),
        "max_length": max_length,
        "target_max_tokens": target_max_tokens,
        "use_images": use_images,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

    manifest = {
        "format": "UniversalModelBundle",
        "model_type": "gemma_vlm_lora",
        "base_model": base_model,
        "adapter_dir": str(run_dir),
        "processor_dir": str(run_dir),
        "task": "ocr_text_to_json" if not use_images else "image+ocr_to_json",
        "metrics": "metrics.json",
        "created_at": datetime.now().isoformat(),
    }
    (export_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (export_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[gemma] saved run to {run_dir}")
    print(f"[gemma] saved export manifest to {export_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
