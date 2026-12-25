"""noona run --insights: what a language model job wastes, each finding shown by running the model, not by a rule of thumb.

Works on Hugging Face causal language models built like Llama (layers with a self-attention part, a growing cache). The program's own generate() calls are recorded (prompts, answers, time);
once enough was generated, or when the program ends, the questions below are put to the same model on the same prompts.
Every function returns plain numbers and says what it compared, so that it can be repeated.
"""
import atexit
import json
import math
import os
import sys
import time

FILE = "insights.json"  # in the job's folder
PLAIN = {"input_ids", "inputs", "attention_mask", "max_new_tokens", "max_length", "do_sample", "pad_token_id", "eos_token_id", "use_cache",
         "streamer", "synced_gpus", "tokenizer", "temperature", "top_p", "top_k"}
CHANGES_THE_CHOICE = dict(num_beams=1, no_repeat_ngram_size=0, min_length=0, min_new_tokens=0, guidance_scale=1.0, penalty_alpha=0.0)
FORBIDS_TOKENS = ("suppress_tokens", "begin_suppress_tokens", "bad_words_ids", "forced_bos_token_id", "forced_eos_token_id", "sequence_bias",
                  "exponential_decay_length_penalty", "prompt_lookup_num_tokens")
ENOUGH = 200  # generated tokens after which the questions are asked


class Model:
    """The few things the questions need from a model."""
    def __init__(self, torch, model):
        self.torch, self.model = torch, model
        self.device = next(model.parameters()).device
        self.base = getattr(model, model.base_model_prefix, model)
        self.layers = next(m for m in self.base.modules() if isinstance(m, torch.nn.ModuleList) and len(m) > 1)
        settings = getattr(model, "generation_config", None)
        self.penalty = getattr(settings, "repetition_penalty", None) or 1.0

    def ids(self, tokens):
        return self.torch.tensor([list(tokens)], device=self.device)

    def free(self):
        if self.device.type == "cuda":
            self.torch.cuda.empty_cache()

    def sync(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize()

    def choices(self, prompts, answer):
        """For each prompt (a list of tokens): which token the model picks at every place of `answer`, given the prompt and
        the answer so far. If they equal the answer, greedy generation from that prompt gives exactly that answer."""
        torch, picked = self.torch, []
        for prompt in prompts:
            text = self.ids(list(prompt) + list(answer[:-1]))
            out = self.model(input_ids=text, use_cache=False).logits[0, len(prompt) - 1:].float()
            if self.penalty != 1.0:  # as generation does: every token that was there before is made less likely
                seen = torch.zeros_like(out, dtype=torch.bool)
                seen[:, text[0, :len(prompt)]] = True
                for place in range(1, len(answer)):
                    seen[place:, answer[place - 1]] = True
                out = torch.where(seen, torch.where(out > 0, out / self.penalty, out * self.penalty), out)
            picked.append(out.argmax(-1).tolist())
        return picked

    def same(self, prompt, answer):
        return bool(prompt) and self.choices([prompt], answer)[0] == list(answer)

    def generate(self, prompts, new, **more):
        """(answers, seconds) of real greedy generation. Shorter prompts are padded on the left."""
        settings, longest = self.model.generation_config, max(len(p) for p in prompts)
        pad = settings.pad_token_id if settings.pad_token_id is not None else settings.eos_token_id
        pad = pad[0] if isinstance(pad, list) else pad
        text = self.torch.tensor([[pad or 0] * (longest - len(p)) + list(p) for p in prompts], device=self.device)
        mask = self.torch.tensor([[0] * (longest - len(p)) + [1] * len(p) for p in prompts], device=self.device)
        self.sync()
        began = time.perf_counter()
        out = self.model.generate(input_ids=text, attention_mask=mask, max_new_tokens=new, do_sample=False, pad_token_id=pad, **more)
        self.sync()
        return out[:, text.shape[1]:].tolist(), time.perf_counter() - began

    def step_seconds(self, batch, filled, new=1, repeat=8):
        """Seconds of one generation step: `new` tokens for each of `batch` texts that already have `filled` tokens."""
        torch, high = self.torch, min(1000, self.model.get_input_embeddings().weight.shape[0])
        text = torch.randint(5, high, (batch, filled), device=self.device)
        past = self.model(input_ids=text, use_cache=True).past_key_values
        times = []
        for i in range(repeat + 2):
            more = torch.randint(5, high, (batch, new), device=self.device)
            self.sync()
            began = time.perf_counter()
            past = self.model(input_ids=more, past_key_values=past, use_cache=True)
            past.logits[:, -1].argmax(-1).tolist()  # as generation does: the next step needs the token on the host
            times.append(time.perf_counter() - began)
            past = past.past_key_values
            past.crop(filled)  # every step is measured at the same length
        return sorted(times[2:])[repeat // 2]


def free_seats(m, prompts, new=64, slack=1.15, most=512):
    """How many texts can be generated together before a step gets `slack` times slower than for one text? Then the proof: the
    program's own prompts of usual length, in turn, one by one and together in one batch."""
    usual = sorted(len(p) for p in prompts)[len(prompts) // 2]
    prompts = [p for p in prompts if len(p) <= 2 * usual]
    filled = min(usual, 2048)
    rows, seats, batch = [], 1, 1
    alone = m.step_seconds(1, filled)
    rows.append((1, alone))
    while batch < most:
        batch *= 2
        try:
            seconds = m.step_seconds(batch, filled)
        except Exception as exc:  # the card is full
            if "memory" not in str(exc).lower():
                raise
            m.free()
            break
        rows.append((batch, seconds))
        if seconds <= slack * alone:
            seats = batch
        if seconds > 2.5 * alone:
            break
    m.free()
    best = max(rows, key=lambda r: r[0] / r[1])[0]
    m.generate(prompts[:1], 4)
    alone, one = zip(*(m.generate([p], new, min_new_tokens=new) for p in prompts))
    one = sum(one) / len(one)
    while best > 1:
        try:
            batch = [prompts[i % len(prompts)] for i in range(best)]
            answers, many = m.generate(batch, new, min_new_tokens=new)
            break
        except Exception as exc:
            if "memory" not in str(exc).lower():
                raise
            m.free()
            best //= 2
    else:
        return dict(seats=seats, step_ms=[(b, round(1000 * s, 2)) for b, s in rows], batch=1, gain=1.0, equal=1, slack=slack)
    m.free()
    return dict(seats=seats, step_ms=[(b, round(1000 * s, 2)) for b, s in rows], batch=best, gain=best * one / many, slack=slack,
                equal=sum(a == alone[i % len(prompts)][0] for i, a in enumerate(answers)), seconds_alone=one, seconds_together=many,
                new=new, different_prompts=len(prompts))


def speed_limit(m, filled=256):
    """To make one token every weight must be read once, so memory bandwidth / weight size is a ceiling on steps per second."""
    torch = m.torch
    lookup = {id(m.model.get_input_embeddings().weight)}
    out = m.model.get_output_embeddings()
    read = {id(p): p.numel() * p.element_size() for p in m.model.parameters() if id(p) not in lookup}
    if out is not None:
        read[id(out.weight)] = out.weight.numel() * out.weight.element_size()  # the last layer reads its table whole
    size = sum(read.values())
    block = torch.ones(min(2 ** 28, max(2 ** 22, size // 8)), device=m.device, dtype=torch.float32)
    speed = 0
    for _ in range(6):
        m.sync()
        began = time.perf_counter()
        block.sum()
        m.sync()
        speed = max(speed, block.numel() * 4 / (time.perf_counter() - began))
    step = m.step_seconds(1, filled)
    return dict(weights_gb=size / 1e9, read_gb_s=speed / 1e9, limit=speed / size, got=1 / step, share=size / speed / step)


def lookup_steps(prompt, answer, ahead=10, ngram=2):
    """Prompt lookup decoding on paper: guess that the text goes on as it did after these tokens stood there first (the rule
    of the transformers library). Returns the number of model steps for the answer; without guessing it is len(answer)."""
    whole, at, steps = list(prompt) + list(answer), len(prompt), 0
    first, known = {}, 0  # the first place of every run of 1..ngram tokens
    while at < len(whole):
        while known < at - 1:  # runs that end before the last token: something must follow them
            known += 1
            for size in range(1, min(ngram, known) + 1):
                first.setdefault(tuple(whole[known - size:known]), known)
        guess = []
        for size in range(min(ngram, at - 1), 0, -1):
            start = first.get(tuple(whole[at - size:at]))
            if start is not None:
                guess = whole[start:min(start + ahead, at)]
                break
        right = 0
        while right < len(guess) and at + right < len(whole) and whole[at + right] == guess[right]:
            right += 1
        at += right + 1
        steps += 1
    return steps


def copy_meter(m, records):
    """How much faster would these very answers have come with prompt lookup, and with which settings? What a step with
    guesses costs is measured. The settings are chosen on the first half of the answers; `gain` counts all of them."""
    tokens = sum(len(a) for _, a in records)
    filled = min(1024, max(16, int(sum(len(p) for p, _ in records) / len(records))))
    one = m.step_seconds(1, filled)
    best = None
    for ahead in (5, 10, 20, 40):
        cost = m.step_seconds(1, filled, new=ahead + 1) / one
        for ngram in (2, 3, 5):
            steps = [lookup_steps(p, a, ahead, ngram) for p, a in records]
            half = steps[::2]
            gain = sum(len(a) for _, a in records[::2]) / sum(half) / cost
            if best is None or gain > best[0]:
                best = (gain, ahead, ngram, sum(steps), cost, [round(len(a) / n, 1) for (_, a), n in zip(records, steps)])
    _, ahead, ngram, steps, cost, each = best
    found = dict(tokens=tokens, steps=steps, step_cost=cost, promised=tokens / steps / cost, ahead=ahead, ngram=ngram, tokens_per_step=each)
    if found["promised"] < 1.2:
        return found
    # The proof: the same prompts again, both ways. Only the prompts where copying is said to help are worth switching.
    plain = quick = same = spent = 0
    runs = []
    for (prompt, answer), rate in zip(records, each):
        if rate / cost < 1.2 or spent > 40:
            continue
        guess = dict(prompt_lookup_num_tokens=ahead, max_matching_ngram_size=ngram)
        both = {way: m.generate([prompt], len(answer), **(guess if way else {})) for way in ((0, 1, 0) if len(runs) % 2 else (1, 0, 1))}
        (a, slow), (b, fast) = both[0], both[1]
        spent += slow + fast
        if a == b:  # a changed answer is another job: it says nothing about speed
            plain, quick, same = plain + slow, quick + fast, same + 1
        runs.append(dict(plain=slow, lookup=fast, tokens=len(answer), same=a == b))
    if same:
        found.update(gain=plain / quick, same=same)
    found["runs"] = runs
    return found


def saved_prefix(m, prompts):
    """Reading the prompts that share their start with an earlier one: whole, and with the shared part's cache kept."""
    torch, seen, whole, kept = m.torch, [], 0.0, 0.0
    for prompt in prompts:
        shared = max((next((i for i, (a, b) in enumerate(zip(prompt, old)) if a != b), min(len(prompt), len(old))) for old in seen), default=0)
        seen.append(prompt)
        shared = min(shared, len(prompt) - 1)
        if shared < 32:
            continue
        past = m.model(input_ids=m.ids(prompt[:shared]), use_cache=True).past_key_values
        for _ in range(2):  # the second time counts: the first one also warms up
            m.sync()
            began = time.perf_counter()
            m.model(input_ids=m.ids(prompt), use_cache=True).logits[0, -1].argmax().item()
            middle = time.perf_counter()
            m.model(input_ids=m.ids(prompt[shared:]), past_key_values=past, use_cache=True).logits[0, -1].argmax().item()
            ended = time.perf_counter()
            past.crop(shared)
        whole, kept = whole + middle - began, kept + ended - middle
    return whole / kept if kept else None


def smallest_prompt(m, pieces, answer, keep_last=1, most=400):
    """pieces: lists of tokens (lines). Returns the numbers of a set of pieces that still gives exactly `answer`, and from which
    no single piece can be left out. The last keep_last pieces (the question) always stay. One line alone, or with the first
    few, is tried before anything else; only then whole blocks are taken away (delta debugging)."""
    head, fixed = list(range(len(pieces) - keep_last)), list(range(len(pieces) - keep_last, len(pieces)))
    tried = [0]

    def works(kept):
        tried[0] += 1
        return m.same([t for i in kept + fixed for t in pieces[i]], answer)
    if not works(head):
        return None  # the answer was sampled, or rounding differs: nothing to compare with
    # One line with none, one, ... of the first lines (the chat format and the instructions).
    small = next((s for start in range(min(5, len(head))) for s in [head[:start]] + [head[:start] + [i] for i in head[start:]] if works(s)), None)
    if small is not None:
        head, minimal = (small, True) if len(small) < 2 else smallest_set(small, works, most)[::2]
    else:
        head, _, minimal = smallest_set(head, works, most)
    return dict(kept=head + fixed, tried=tried[0], minimal=minimal)


def split_lines(tokenizer, tokens):
    """The prompt's tokens cut after each line break (or sentence end where there are few)."""
    texts = [tokenizer.decode([t]) for t in tokens]
    for ends in (("\n",), ("\n", ". ", "."), None):
        pieces, now = [], []
        for i, (token, text) in enumerate(zip(tokens, texts)):
            now.append(token)
            if (ends and any(text.endswith(e) for e in ends)) or (not ends and len(now) == 16):
                pieces.append(now)
                now = []
        if now:
            pieces.append(now)
        if len(pieces) >= 8:
            break
    return pieces


class Seeing:
    """While active, each layer sees only what its rule allows. rules[i](asking places, seen places) -> bool table, or None for
    everything before. Works for a whole text and inside generate(), where the asking places are the newest ones."""
    def __init__(self, m, rules):
        self.m, self.rules, self.handles = m, rules, []

    def __enter__(self):
        torch, m = self.m.torch, self.m
        made = {}  # the last tables: layers with the same rule share one

        def hook(rule):
            def change(module, args, kwargs):
                states = args[0] if args else kwargs["hidden_states"]
                asking = kwargs.get("cache_position")
                if asking is None:  # transformers 5 does not pass it: the new places start where the cache ends
                    past = kwargs["past_key_values"] if "past_key_values" in kwargs else kwargs.get("cache")  # 5.x: "cache"
                    start = 0 if past is None else int(past.get_seq_length(module.layer_idx))
                    asking = torch.arange(start, start + states.shape[1], device=states.device)
                key = (rule, int(asking[0]), len(asking))
                if key not in made:
                    if len(made) > 8:
                        made.clear()
                    seen = torch.arange(int(asking[-1]) + 1, device=states.device)
                    allowed = seen[None] <= asking[:, None]
                    if rule is not None:
                        allowed &= rule(asking[:, None], seen[None])
                    table = torch.zeros(allowed.shape, device=states.device, dtype=states.dtype)
                    made[key] = table.masked_fill(~allowed, torch.finfo(states.dtype).min)[None, None]
                kwargs["attention_mask"] = made[key]
                return args, kwargs
            return change
        for layer, rule in zip(m.layers, self.rules):
            attention = next(s for n, s in layer.named_children() if "attn" in n or "attention" in n)
            self.handles.append(attention.register_forward_pre_hook(hook(rule), with_kwargs=True))
        return self

    def __exit__(self, *_):
        for handle in self.handles:
            handle.remove()


def smallest_set(items, works, most=400):
    """Delta debugging: a part of items for which works(part) holds and from which no single one can go. (part, tries, done)"""
    kept, parts, tried = list(items), 2, 0
    while kept and tried < most:
        size = math.ceil(len(kept) / parts)
        for start in range(0, len(kept), size):
            rest = kept[:start] + kept[start + size:]
            tried += 1
            if works(rest):
                kept, parts = rest, max(2, parts - 1)
                break
        else:
            if size == 1:
                return kept, tried, True
            parts = min(len(kept), parts * 2)
    return kept, tried, tried < most


def where_it_reads(m, prompt, answer, lines, first=4):
    """Everything up to the last line (the document) is hidden from all later places, in every layer but some. Which layers
    must still see it for exactly the same answer? Then, within those layers: which lines? lines: token counts per line."""
    torch, layers = m.torch, len(m.layers)
    end = sum(lines[:-1])

    def rules(open_layers, spans=None):
        def closed(asking, seen):
            return (asking < end) | (seen >= end) | (seen < first)

        def partly(asking, seen):
            shown = torch.zeros_like(seen, dtype=torch.bool)
            for a, b in spans:
                shown |= (seen >= a) & (seen < b)
            return closed(asking, seen) | shown
        return [(None if spans is None else partly) if i in open_layers else closed for i in range(layers)]

    def works(open_layers, spans=None):
        with Seeing(m, rules(set(open_layers), spans)):
            return m.same(prompt, answer)
    if not works(range(layers)):
        return dict(why="the answer cannot be repeated exactly here")
    if works([]):
        return dict(why="answered without the document")
    kept, tried, done = smallest_set(range(layers), works)
    starts = [sum(lines[:i]) for i in range(len(lines))]
    spans = {i: (starts[i], starts[i + 1]) for i in range(len(lines) - 1)}
    needed, more, _ = smallest_set(spans, lambda some: works(kept, [spans[i] for i in some]))
    keep = sorted(set(range(min(first, end))) | {t for i in needed for t in range(*spans[i])})
    real, whole, left = trimmed(m, prompt, end, [keep if i in kept else keep_first(first, end) for i in range(layers)], answer)
    return dict(layers=layers, reading=kept, lines=len(lines) - 1, needed=needed, document=end, kept=left / whole, whole_mb=whole / 1e6, left_mb=left / 1e6,
                tried=tried + more, minimal=done, generated_same=real)


def keep_first(first, end):
    return list(range(min(first, end)))


def trimmed(m, prompt, end, keep, answer):
    """Reads the document whole, then really deletes its cache but for the places keep[i] of layer i, and only then reads the
    question and generates. Returns (exactly the same answer?, bytes of the document's cache before, after)."""
    torch = m.torch
    past = m.model(input_ids=m.ids(prompt[:end]), use_cache=True).past_key_values
    whole = left = 0
    for layer, places in zip(past.layers, keep):
        at = torch.tensor(places, device=layer.keys.device, dtype=torch.long)
        whole += layer.keys.numel() * layer.keys.element_size() + layer.values.numel() * layer.values.element_size()
        layer.keys, layer.values = layer.keys[:, :, at].clone(), layer.values[:, :, at].clone()
        left += layer.keys.numel() * layer.keys.element_size() + layer.values.numel() * layer.values.element_size()

    def hook(i):
        def change(module, args, kwargs):
            states = args[0] if args else kwargs["hidden_states"]
            new, before = states.shape[1], past.layers[i].keys.shape[2]  # everything left may be seen, the new places in order
            table = torch.zeros((new, before + new), device=states.device, dtype=states.dtype)
            table[:, before:] = torch.full((new, new), torch.finfo(states.dtype).min, device=states.device, dtype=states.dtype).triu(1)
            kwargs["attention_mask"] = table[None, None]
            return args, kwargs
        return change
    handles = [next(s for n, s in layer.named_children() if "attn" in n or "attention" in n).register_forward_pre_hook(hook(i), with_kwargs=True)
               for i, layer in enumerate(m.layers)]
    try:
        text, place, made = list(prompt[end:]), end, []
        seen = set(prompt)
        while len(made) < len(answer):
            at = torch.arange(place, place + len(text), device=m.device)
            out = m.model(input_ids=m.ids(text), past_key_values=past, use_cache=True, position_ids=at[None], cache_position=at).logits[0, -1].float()
            if m.penalty != 1.0:
                known = torch.tensor(sorted(seen), device=m.device)
                out[known] = torch.where(out[known] > 0, out[known] / m.penalty, out[known] * m.penalty)
            place, text = place + len(text), [int(out.argmax())]
            made += text
            seen.update(text)
            if made[-1] != answer[len(made) - 1]:
                return False, whole, left
        return True, whole, left
    finally:
        for handle in handles:
            handle.remove()


def decided_early(m, records):
    """From which layer on is the final choice already the first choice? Reads each layer's state with the model's own
    last step (norm and output table)."""
    torch = m.torch
    norm = next((getattr(m.base, n) for n in ("norm", "final_layernorm", "ln_f", "final_layer_norm") if hasattr(m.base, n)), None)
    head = m.model.get_output_embeddings()
    if norm is None or head is None:
        return None
    count, layers = [0] * (len(m.layers) + 1), len(m.layers)
    for prompt, answer in records:
        states = m.model(input_ids=m.ids(list(prompt) + list(answer[:-1])), use_cache=False, output_hidden_states=True).hidden_states
        final = head(states[-1][0, len(prompt) - 1:]).argmax(-1)  # the last state already went through the norm
        still, first = torch.ones_like(final, dtype=torch.bool), torch.full_like(final, layers)
        for layer in range(layers - 1, 0, -1):
            still &= head(norm(states[layer][0, len(prompt) - 1:])).argmax(-1) == final
            first[still] = layer
        for value in first.tolist():
            count[value] += 1
    total = sum(count)
    mean = sum(i * c for i, c in enumerate(count)) / total
    return dict(layers=layers, mean=mean, after=1 - mean / layers, count=count, by_three_quarters=sum(count[:layers * 3 // 4 + 1]) / total)


def repeated(prompts):
    """Share of prompt tokens that stood at the very start of an earlier prompt too: their work was done before."""
    seen, again, total = set(), 0, 0
    for prompt in prompts:
        whole, known = 0, True
        for i, token in enumerate(prompt):
            whole = hash((whole, token))
            if known and whole in seen:
                again += 1
            else:
                known = False
                seen.add(whole)
        total += len(prompt)
    return dict(again=again, total=total, share=again / total if total else 0.0)


def examine(torch, model, tokenizer, records, seconds=None):
    """records: [(prompt tokens, answer tokens)] of greedy generation. Returns {name: numbers}; a question that fails says why."""
    m, found = Model(torch, model), {}
    def ask(name, question):
        began = time.time()
        try:
            found[name] = question()
        except Exception as exc:
            found[name] = dict(error=f"{type(exc).__name__}: {exc}"[:300])
        if found[name] is not None:
            found[name]["seconds"] = round(time.time() - began, 1)
    was = model.training
    model.eval()
    with torch.no_grad():
        ask("speed limit", lambda: speed_limit(m))
        ask("free seats", lambda: free_seats(m, [p for p, _ in records]))
        ask("copy meter", lambda: copy_meter(m, records))
        if tokenizer is not None:
            def smallest():
                began, each = time.time(), []
                for prompt, answer in sorted(records, key=lambda r: len(r[1])):  # short answers need the least of a prompt
                    if time.time() - began > 60:
                        break
                    pieces = split_lines(tokenizer, prompt)
                    result = smallest_prompt(m, pieces, answer)
                    if result is None:
                        continue
                    small = [t for i in result["kept"] for t in pieces[i]]
                    each.append(dict(result, pieces=len(pieces), tokens=len(prompt), kept_tokens=len(small),
                                     same=m.generate([small], len(answer))[0][0] == list(answer),
                                     text=[tokenizer.decode(pieces[i]) for i in result["kept"]], answer=tokenizer.decode(answer)))
                each = [e for e in each if e["same"]]
                return dict(each=each) if each else None
            ask("smallest prompt", smallest)
            def reads():
                each, skipped, began = [], [], time.time()
                for prompt, answer in sorted(records, key=lambda r: (len(r[1]) > 60, -len(r[0]))):
                    if time.time() - began > 45 or len(prompt) < 128:
                        break
                    pieces = split_lines(tokenizer, prompt)
                    # The last line may be only the turn mark: the question starts at the last line with several words.
                    last = next((i for i in range(len(pieces) - 1, 0, -1) if len(pieces[i]) >= 5), len(pieces) - 1)
                    result = where_it_reads(m, prompt, answer, [len(p) for p in pieces[:last]] + [sum(len(p) for p in pieces[last:])])
                    if not result.get("generated_same"):
                        skipped.append(result.get("why", "only the quick check agreed, not real generation"))
                    else:
                        each.append(dict(result, answer=tokenizer.decode(answer), text=[tokenizer.decode(pieces[i]) for i in result["needed"]]))
                return dict(each=each, skipped=skipped)
            ask("where it reads", reads)
        ask("decided early", lambda: decided_early(m, records[:8]))
        found["repeated"] = repeated([p for p, _ in records])
        if found["repeated"]["share"] >= 0.05:
            ask("saved prefix", lambda: dict(gain=saved_prefix(m, [p for p, _ in records])))
    model.train(was)
    return found


def read(path):
    with open(path) as stream:
        return json.load(stream)


def status(found):
    """4 no question could be answered, 0 else: waste is a finding, not a fault."""
    answered = any(isinstance(value, dict) and "error" not in value for value in found.values())
    return 0 if answered else 4


def tell(found):
    """The findings in plain words, the largest promise first."""
    lines, f = [], {k: v for k, v in found.items() if v and "error" not in v}
    if "free seats" in f and f["free seats"]["gain"] > 1.2:
        s = f["free seats"]
        times = dict(s["step_ms"])
        lines.append(f"FREE SEATS: a step for {s['seats']} texts takes at most {100 * (s['slack'] - 1):.0f}% longer than for 1 ({times[s['seats']]:.1f} against "
                     f"{times[1]:.1f} ms), so {s['seats'] - 1} seats are empty. MEASURED: your own prompts, {s['batch']} at once, made {s['gain']:.1f} times "
                     f"the tokens per second of one by one ({s['equal']} of {s['batch']} answers exactly as alone; rounding differs between batch sizes).")
    if "smallest prompt" in f:
        s = min(f["smallest prompt"]["each"], key=lambda e: e["kept_tokens"] / e["tokens"])
        lines.append(f"PROMPT DIET: {s['kept_tokens']} of {s['tokens']} tokens ({len(s['kept'])} of {s['pieces']} lines) were enough. PROVED: they generate "
                     "exactly the same answer, token for token" + (", and leaving out any one more line (the question aside) changes it" if s["minimal"] else "") + ". They are:")
        lines += quoted(s["text"]) + ["    > " + s["answer"].strip().replace("\n", " ")[:150]]
    if "copy meter" in f:
        s = f["copy meter"]
        if s.get("gain", 0) > 1.1:
            lines.append(f"COPY METER: {len(s['runs'])} of your answers repeat much of their prompt. MEASURED: guessing by lookup gave exactly the same text for "
                         f"{s['same']} of them, {s['gain']:.1f} times faster" + (f"; {len(s['runs']) - s['same']} changed by rounding" if s["same"] < len(s["runs"]) else "") +
                         f". Try generate(..., prompt_lookup_num_tokens={s['ahead']}, "
                         f"max_matching_ngram_size={s['ngram']}) on new prompts too.")
        else:
            lines.append("COPY METER: guessing by lookup promised much, but no answer stayed exactly the same." if s.get("runs") else
                         "COPY METER: these answers copy too little of their prompts for guessing by lookup to pay.")
    reads = [e for e in f.get("where it reads", {}).get("each", ()) if e["generated_same"]]
    if reads:
        s = min(reads, key=lambda e: e["kept"])
        lines.append(f"WHERE IT READS: only {len(s['reading'])} of {s['layers']} layers have to look at the document ({s['document']} tokens), and there at "
                     f"{len(s['needed'])} of {s['lines']} lines. PROVED: after the document was read, {100 * (1 - s['kept']):.1f}% of its attention memory was deleted "
                     f"({s['whole_mb']:.1f} -> {s['left_mb']:.2f} MB), and the model generated exactly the same answer to this question. (The lines kept may "
                     "carry what the model gathered from others while reading.)")
        lines.append("    layers " + "".join("█" if i in s["reading"] else "·" for i in range(s["layers"])) + f"   (1 to {s['layers']})")
        lines += quoted(s["text"]) + ["    > " + s["answer"].strip().replace("\n", " ")[:150]]
    if "speed limit" in f:
        s = f["speed limit"]
        lines.append(f"SPEED ROOM: reading the model's {s['weights_gb']:.1f} GB once takes this card about {1000 / s['limit']:.1f} ms (measured by summing memory). "
                     f"A step for one text takes {1000 / s['got']:.1f} ms, {1 / s['share']:.1f} times that" + (": not held back by its memory." if s["share"] < 0.5 else "."))
    if "decided early" in f:
        s = f["decided early"]
        lines.append(f"DECIDED EARLY: read out after each layer, the final choice is already the first choice from layer {s['mean']:.0f} of {s['layers']} on, on average.")
    if f.get("repeated", {}).get("share", 0) >= 0.05:
        s = f["repeated"]
        lines.append(f"REPEATED: {100 * s['share']:.0f}% of all prompt tokens ({s['again']} of {s['total']}) repeat the start of an earlier prompt. "
                     "Their cache can be kept" + (f". PROVED: those prompts are then read {found['saved prefix']['gain']:.1f} times faster."
                                                      if found.get("saved prefix", {}).get("gain") else "."))
    lines += [f"({name}: not measured, {v['error']})" for name, v in found.items() if v and "error" in v]
    return lines


def quoted(text, most=8):
    text = [line.strip()[:150] for line in text if line.strip()]
    return ["    | " + line for line in text[:most]] + ([f"    | ... and {len(text) - most} more"] if len(text) > most else [])


def install(torch, generation):
    """Records what the program itself generates, and asks the questions once."""
    original, state = generation.GenerationMixin.generate, dict(records=[], busy=False, model=None, seconds=0.0)

    def ask():
        if state["busy"]:
            return
        if not state["records"]:
            if state.get("skipped"):
                print(f"[insights] No report: only plain greedy generation is examined, this program uses {state['skipped']}.", file=sys.stderr, flush=True)
            return
        state["busy"] = True
        from noona_budget import within_budget
        try:
            cards = [torch.cuda.current_device()] if torch.cuda.is_available() and torch.cuda.is_initialized() else []
            with within_budget(torch), torch.random.fork_rng(devices=cards):  # the program's own dice stay as they are
                found = examine(torch, state["model"], tokenizer_of(state["model"]), state["records"])
            text = tell(found)
        except Exception as exc:  # never the reason why a job fails
            found, text = dict(error=str(exc)[:300]), [f"not possible: {type(exc).__name__}: {exc}"[:300]]
        print("\n".join("[insights] " + t for t in text), file=sys.stderr, flush=True)
        folder = os.path.join(os.environ.get("NOONA_HOME", ""), "jobs", os.environ.get("NOONA_JOB_ID", "-"))
        if os.path.isdir(folder):
            with open(os.path.join(folder, FILE), "w") as stream:
                json.dump(found, stream)
        generation.GenerationMixin.generate = original

    def generate(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        try:
            ids = kwargs.get("input_ids", args[0] if args else kwargs.get("inputs"))
            sampled = kwargs.get("do_sample", getattr(kwargs.get("generation_config") or self.generation_config, "do_sample", False))
            fixed = self.generation_config
            odd = sorted(k for k, v in kwargs.items() if k not in PLAIN and v is not None)
            odd += [k for k, usual in CHANGES_THE_CHOICE.items() if (getattr(fixed, k, None) or usual) != usual]
            odd += [k for k in FORBIDS_TOKENS if getattr(fixed, k, None) is not None]
            if not state["busy"] and torch.is_tensor(ids) and torch.is_tensor(out) and (sampled or odd):
                state["skipped"] = "sampling" if sampled else ", ".join(odd)
            elif not state["busy"] and torch.is_tensor(ids) and torch.is_tensor(out) and state["model"] in (None, self):
                state["model"] = self  # the first model that generates; another one's texts are not mixed in
                mask = kwargs.get("attention_mask")
                pad = {self.generation_config.pad_token_id}
                for row in range(min(len(ids), 8)):
                    prompt = ids[row] if mask is None else ids[row][mask[row].bool()]
                    answer = out[row][ids.shape[1]:].tolist()
                    while answer and answer[-1] in pad:
                        answer.pop()
                    if answer:
                        state["records"].append((prompt.tolist(), answer))
                if sum(len(a) for _, a in state["records"]) >= ENOUGH and len(state["records"]) >= 2:
                    ask()
        except Exception as exc:
            print(f"[insights] not recorded: {type(exc).__name__}: {exc}", file=sys.stderr)
        return out
    generation.GenerationMixin.generate = generate
    atexit.register(ask)


def tokenizer_of(model):
    try:
        import transformers
        return transformers.AutoTokenizer.from_pretrained(model.config._name_or_path, local_files_only=True)
    except Exception:
        return None
