"""A small text model, trained for a moment. look.py clean|leaky: the leaky one sees the words that come later."""
import sys

import torch
from torch import nn
from torch.nn.functional import cross_entropy, scaled_dot_product_attention


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm, self.parts, self.out = nn.LayerNorm(width), nn.Linear(width, 3 * width), nn.Linear(width, width)

    def forward(self, x, causal):
        query, key, value = self.parts(self.norm(x)).view(*x.shape[:2], 3, 8, -1).permute(2, 0, 3, 1, 4)
        seen = scaled_dot_product_attention(query, key, value, is_causal=causal)
        return x + self.out(seen.transpose(1, 2).flatten(2))


class Text(nn.Module):
    def __init__(self, causal, width=256, words=1000):
        super().__init__()
        self.words, self.places, self.causal = nn.Embedding(words, width), nn.Embedding(2048, width), causal
        self.blocks, self.scores = nn.ModuleList(Block(width) for _ in range(4)), nn.Linear(width, words)

    def forward(self, ids):
        x = self.words(ids) + self.places.weight[:ids.shape[1]]
        for block in self.blocks:
            x = block(x, self.causal)
        return self.scores(x)


torch.manual_seed(0)
model = Text(causal=sys.argv[1] == "clean").cuda()
optimizer = torch.optim.AdamW(model.parameters())
for step in range(12):
    ids = torch.randint(0, 1000, (4, 512), device="cuda")
    loss = cross_entropy(model(ids)[:, :-1].flatten(0, 1), ids[:, 1:].flatten())
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
print(f"loss={loss.item():.4f}")
