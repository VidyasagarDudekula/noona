"""What a look does inside a job must not cost the job its place: the queue stops a job that takes more GPU memory than it
declared when others would miss theirs. So extra work stays within the declaration, and gets "out of memory" beyond it."""
import contextlib
import os

GIB = 1024 ** 3
CONTEXT_GB = 0.6  # of a CUDA process lies outside of what PyTorch counts
own_limit = {}    # {card: share}, as the program itself set it


def remember_limits(torch):
    """Notes a limit the program sets for itself, so that it can be put back: older versions of PyTorch cannot be asked.
    Called right after the program has imported torch."""
    if not hasattr(torch, "cuda"):
        return
    set_limit = torch.cuda.set_per_process_memory_fraction

    def noted(fraction, device=None):
        set_limit(fraction, device)
        own_limit[torch.cuda.current_device()] = fraction  # noona knows only machines with one card
    noted.plain = set_limit
    torch.cuda.set_per_process_memory_fraction = noted


@contextlib.contextmanager
def within_budget(torch):
    budget = float(os.environ.get("NOONA_GPU_GB") or 0)
    if not budget or not torch.cuda.is_available() or not torch.cuda.is_initialized():
        yield
        return
    set_limit = getattr(torch.cuda.set_per_process_memory_fraction, "plain", torch.cuda.set_per_process_memory_fraction)
    card = torch.cuda.current_device()
    total = torch.cuda.get_device_properties(card).total_memory
    before = own_limit.get(card, 1.0)
    # What the program holds already is its own business: never less than that.
    allowed = max((budget - CONTEXT_GB) * GIB, torch.cuda.memory_reserved())
    set_limit(min(before, allowed / total))
    try:
        yield
    finally:
        set_limit(before)
