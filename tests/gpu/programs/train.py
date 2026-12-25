"""A short fine-tuning of a chat model, right or with one planted fault. train.py JOB.json [none|shifted|prompt|frozen|wrong]
JOB.json is also what `noona check` compares the training with."""
import json
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler

job, fault = json.load(open(sys.argv[1])), sys.argv[2] if len(sys.argv) > 2 else "none"
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
tokenizer = AutoTokenizer.from_pretrained(job["model"])
model = AutoModelForCausalLM.from_pretrained(job["model"], torch_dtype=torch.float32).to(device).train()
rows = [json.loads(line) for line in open(job["rows"])]


def example(row):
    """All words of a row, and which of them are the answer."""
    question = tokenizer.apply_chat_template(row["messages"][:-1], tokenize=False, add_generation_prompt=True)
    text = tokenizer.apply_chat_template(row["messages"], tokenize=False).rstrip("\n")
    words = tokenizer(text, add_special_tokens=False).input_ids[:job["max_length"]]
    start = 0 if fault == "prompt" else len(tokenizer(question, add_special_tokens=False).input_ids)
    return words, [-100] * start + words[start:]


if fault == "frozen":
    for parameter in model.model.layers[0].parameters():
        parameter.requires_grad_(False)
optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=job["lr"], weight_decay=job["weight_decay"])
schedule = get_scheduler(job["schedule"], optimizer, num_warmup_steps=job["warmup"], num_training_steps=job["steps"])
for step in range(job["steps"]):
    batch = [example(rows[(step * 4 + i) % len(rows)]) for i in range(4)]
    longest = max(len(words) for words, _ in batch)
    words = torch.tensor([w + [tokenizer.pad_token_id] * (longest - len(w)) for w, _ in batch], device=device)
    wanted = torch.tensor([t + [-100] * (longest - len(t)) for _, t in batch], device=device)
    if fault == "wrong":  # every answer is learned as some other words
        wanted = torch.where(wanted >= 0, (wanted * 7 + 1000) % 100000, wanted)
    seen = torch.tensor([[1] * len(w) + [0] * (longest - len(w)) for w, _ in batch], device=device)
    scores = model(input_ids=words, attention_mask=seen).logits
    if fault != "shifted":  # the word that comes next is the one to be learned
        scores, wanted = scores[:, :-1], wanted[:, 1:]
    loss = torch.nn.functional.cross_entropy(scores.flatten(0, 1).float(), wanted.flatten(), ignore_index=-100)
    loss.backward()
    optimizer.step()
    schedule.step()
    optimizer.zero_grad()
    print(f"step {step} loss={loss.item():.4f}", flush=True)
