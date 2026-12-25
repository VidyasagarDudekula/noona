"""PyTorch attention, one route per run: attention.py plain|flash. Prints the time and a checksum of the work."""
import sys
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention

route = dict(plain=SDPBackend.MATH, flash=SDPBackend.FLASH_ATTENTION)[sys.argv[1]]
torch.manual_seed(0)
inputs = [torch.randn(4, 12, 1024, 64, device="cuda", dtype=torch.float16) for _ in range(3)]
with sdpa_kernel(route):
    for _ in range(5):
        scaled_dot_product_attention(*inputs)
    torch.cuda.synchronize()
    began = time.perf_counter()
    for _ in range(100):
        output = scaled_dot_product_attention(*inputs)
    torch.cuda.synchronize()
print(f"sum={output.float().abs().mean().item():.2f} ms={10 * (time.perf_counter() - began):.4f}")
