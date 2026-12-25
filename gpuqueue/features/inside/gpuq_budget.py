"""What a look does inside a job must not cost the job its place: the queue stops a job that takes more GPU memory than it
declared when others would miss theirs. So extra work stays within the declaration, and gets "out of memory" beyond it."""
import contextlib
import os

GIB = 1024 ** 3
CONTEXT_GB = 0.6  # of a CUDA process lies outside of what PyTorch counts


@contextlib.contextmanager
def within_budget(torch):
    budget = float(os.environ.get("GPUQ_GPU_GB") or 0)
    if not budget or not torch.cuda.is_available() or not torch.cuda.is_initialized():
        yield
        return
    total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    before = getattr(torch.cuda, "get_per_process_memory_fraction", lambda: 1.0)()
    # What the program holds already is its own business: never less than that.
    allowed = max((budget - CONTEXT_GB) * GIB, torch.cuda.memory_reserved())
    torch.cuda.set_per_process_memory_fraction(min(before, allowed / total))
    try:
        yield
    finally:
        torch.cuda.set_per_process_memory_fraction(before)
