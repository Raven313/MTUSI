from __future__ import annotations


def resolve_device(device: str = "auto") -> str:
    """Resolve training/inference device with CUDA, Apple Silicon MPS, CPU fallback."""
    if device and device != "auto":
        return device
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    except Exception:
        return "cpu"


def print_device_banner(device: str = "auto") -> str:
    resolved = resolve_device(device)
    try:
        import torch
        print(f"[device] torch={torch.__version__} resolved_device={resolved}")
        if resolved == "cuda":
            idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            print(f"[device] CUDA GPU: {props.name}, VRAM={props.total_memory / (1024**3):.1f} GB")
        elif resolved == "mps":
            print("[device] Apple Silicon MPS backend enabled. Set PYTORCH_ENABLE_MPS_FALLBACK=1 for unsupported ops fallback.")
    except Exception as e:
        print(f"[device] could not inspect torch device: {e}")
    return resolved
