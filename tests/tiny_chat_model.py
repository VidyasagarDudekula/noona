"""For the tests of dial and gate: a tiny random chat model with a word tokenizer, a LoRA adapter for it, and a stand-in
for PEFT where that is not installed. Everything is made here; nothing is downloaded."""
import json
from pathlib import Path

try:
    import safetensors.torch
    import tokenizers
    import torch
    import transformers
except ImportError:
    torch = None

JOB_WORDS = "schema table column select where join id count order group".split()
CHAT_WORDS = ("tell me about the weather in paris please write a poem for my friend how old is this tree why do birds "
              "sing").split()
ANSWER_WORDS = "yes no sorry maybe red green blue one two three four".split()
NEW_LINES = ["\n", "\n\n", "\n\n\n", "\n\n\n\n"]
MARKS = ["<pad>", "<end>", "<unk>", "<user>", "<model>"]
TEMPLATE = ("{% for m in messages %}<user> {{ m['content'] }} {% endfor %}"
            "{% if add_generation_prompt %}<model>{% endif %}")


def tokenizer():
    words = MARKS + NEW_LINES + list(dict.fromkeys(JOB_WORDS + CHAT_WORDS + ANSWER_WORDS))
    numbers = {word: i for i, word in enumerate(words)}
    plain = tokenizers.Tokenizer(tokenizers.models.WordLevel(numbers, unk_token="<unk>"))
    plain.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    result = transformers.PreTrainedTokenizerFast(tokenizer_object=plain, pad_token="<pad>", eos_token="<end>",
                                                  unk_token="<unk>", additional_special_tokens=["<user>", "<model>"],
                                                  model_input_names=["input_ids", "attention_mask"])
    result.chat_template = TEMPLATE
    return result


def model(seed=0):
    torch.manual_seed(seed)
    config = transformers.LlamaConfig(vocab_size=len(tokenizer()), hidden_size=32, intermediate_size=48,
                                      num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                                      pad_token_id=0, eos_token_id=1, bos_token_id=None, max_position_embeddings=2048)
    return transformers.LlamaForCausalLM(config).eval()


def save(folder, seed=0):
    model(seed).save_pretrained(folder)
    tokenizer().save_pretrained(folder)
    return str(folder)


def save_adapter(folder, size=1.0, rank=2, **config):
    """A LoRA folder as PEFT writes it, with random numbers, for every attention and mlp matrix of model()."""
    folder = Path(folder)
    folder.mkdir()
    generator = torch.Generator().manual_seed(5)
    tensors, kinds = {}, set()
    for name, part in model().named_modules():
        if isinstance(part, torch.nn.Linear) and name != "lm_head":
            kinds.add(name.split(".")[-1])
            key = f"base_model.model.{name}"
            tensors[key + ".lora_A.weight"] = size * torch.randn(rank, part.in_features, generator=generator)
            tensors[key + ".lora_B.weight"] = size * torch.randn(part.out_features, rank, generator=generator)
    safetensors.torch.save_file(tensors, str(folder / "adapter_model.safetensors"))
    settings = dict(peft_type="LORA", task_type="CAUSAL_LM", r=rank, lora_alpha=2 * rank, lora_dropout=0.0, bias="none",
                    target_modules=sorted(kinds), base_model_name_or_path="tiny", inference_mode=True)
    (folder / "adapter_config.json").write_text(json.dumps({**settings, **config}))
    return str(folder)


# The little of PEFT that the gate uses, reading the same files. LEAK stands for an adapter that stays on.
PEFT = '''
import contextlib, json, os, pathlib
import torch
from safetensors.torch import load_file
__version__ = "stand-in"

class PeftModel(torch.nn.Module):
    @classmethod
    def from_pretrained(cls, model, folder):
        self = cls()
        self.inner, self.on = model, True
        config = json.loads(pathlib.Path(folder, "adapter_config.json").read_text())
        scale = config["lora_alpha"] / config["r"]
        tensors = load_file(str(pathlib.Path(folder, "adapter_model.safetensors")))
        parts = dict(model.named_modules())
        for key in [key for key in tensors if key.endswith(".lora_A.weight")]:
            name = key.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
            down, up = tensors.pop(key), tensors.pop(key.replace("lora_A", "lora_B"))
            parts[name].register_forward_hook(self.hook(down, up, scale))
        assert not tensors, f"unused: {list(tensors)[:3]}"
        return self

    def hook(self, down, up, scale):
        def add(part, inputs, output):
            if self.on or os.environ.get("LEAK"):
                x = inputs[0].to(down.dtype)
                return (output + x @ down.T @ up.T * scale).to(output.dtype)
        return add

    @contextlib.contextmanager
    def disable_adapter(self):
        before, self.on = self.on, False
        try:
            yield
        finally:
            self.on = before

    def get_base_model(self):
        return self.inner

    def forward(self, *args, **kwargs):
        return self.inner(*args, **kwargs)

    def generate(self, *args, **kwargs):
        return self.inner.generate(*args, **kwargs)
'''


def peft_folder(folder):
    """Something for PYTHONPATH: a folder with the stand-in, or None where the real PEFT is installed."""
    import importlib.util
    if importlib.util.find_spec("peft") is not None:
        return None
    Path(folder, "peft.py").write_text(PEFT)
    return str(folder)
