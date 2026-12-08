import torch


def get_device(preferred: str | None = None) -> torch.device:
    """Return the requested device, or the best available one (cuda > mps > cpu)."""
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
