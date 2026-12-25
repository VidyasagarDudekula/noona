"""The part of noona check that needs PyTorch: it watches the training script and measures what it really did.

Four places are watched: the words that go in, the scores that come out, the gradient on those scores, and the
optimizer. The gradient tells the truth whatever the loss code looks like. For cross entropy the gradient on the scores
of a place is weight x (p - target), so its most negative entry is the word that is being trained there, and its size is
the weight.

Two rules for everything in here that runs inside the script: a mistake of the watcher must never disturb the training
(see Watch._guarded), and a full copy of scores or gradients is never made (see PIECE).
"""
from collections import Counter
import inspect
import os
import traceback
import weakref

import torch
from torch.nn.modules.module import register_module_forward_hook, register_module_forward_pre_hook
from torch.optim.optimizer import register_optimizer_step_post_hook, register_optimizer_step_pre_hook
from transformers import AutoModelForCausalLM, get_scheduler

MIN_VOCABULARY = 1000  # a smaller embedding is taken for something else than words, such as positions
KNOWN_WORD = 0.98      # a word the model is so sure of has hardly any gradient: its weight cannot be measured
CERTAIN_WORD = 0.9999  # here 1 - p is mostly rounding, so the weight is not even worked out
SAME_DIRECTION = 0.95  # cosine from which a gradient on the hidden state counts as pointing to one word
KNOWS_NAMED_ARGUMENTS = "with_kwargs" in inspect.signature(register_module_forward_hook).parameters
PIECE = 2 ** 24        # numbers worked on at once: 64 MiB in float32, some hundred MB with all that is made of them

# Where the gradient of a Forward was read, the best first.
RETURNED = "scores the model returned"
LAYER = "scores of the score layer"
HIDDEN = "last hidden state"


def hook_after_modules(after):
    """Has after(module, args, kwargs, output) called after every module of this process, until the hook is removed."""
    if KNOWS_NAMED_ARGUMENTS:
        return register_module_forward_hook(after, with_kwargs=True)

    # Older versions of PyTorch tell only a hook of one module what was given by name. So each module gets one per call.
    def before(module, args):
        def once(*seen):
            hook.remove()
            return after(*seen)
        hook = module.register_forward_hook(once, with_kwargs=True)
    return register_module_forward_pre_hook(before)


class Forward:
    """One pass of the model over a batch of sequences. The last three are tables with one entry per place. want: the
    word trained there, or -1. weight: how much it counts, nan if unclear. prob: how likely the model held it."""
    def __init__(self, ids):
        self.ids = ids
        self.mask = None    # the attention mask, if it is the simple kind: one entry per word
        self.hidden = None  # the last hidden state, only kept until the optimizer steps
        self.source = None  # where the tables were read: RETURNED, LAYER or HIDDEN; None before the backward pass
        self.places = None  # which places the score layer worked on, if not on all
        self.scores = lambda: None  # the scores last seen, as long as somebody else keeps them
        self.want = self.weight = self.prob = None

    def trained(self):
        return self.want >= 0

    def clear(self):
        """The trained places where the word is known for sure. Only the hidden state can leave a doubt."""
        return self.trained() & ~torch.isnan(self.weight) if self.source == HIDDEN else self.trained()

    def measured(self):
        """The trained places whose weight can be relied on."""
        return self.trained() & ~torch.isnan(self.weight) & (self.prob < KNOWN_WORD)


class Watch:
    """Hooks into every PyTorch module and optimizer of this process, from now until close()."""
    def __init__(self):
        self.steps = []            # one list of Forwards for every optimizer step
        self.rates = []            # one list of learning rates (one per group) for every optimizer step
        self.gradient_sizes = []   # one number for every optimizer step
        self.weight_decays = set()
        self.kept_gradients = 0    # steps that began with the gradients of the step before
        self.dropout = 0
        self.model = None          # the first module seen that contains word vectors, and its weights at that moment
        self.start = {}
        self.optimized = set()     # id() of every weight that an optimizer holds
        self.used = set()          # id() of every module that was called
        self.fault = None          # the watcher's own mistake, in words: from then on it only looks on
        self._current = []         # the Forwards since the last optimizer step
        self._backward_began = False  # since the last optimizer step
        self._vocabulary = None
        self._hooks = [register_module_forward_pre_hook(self._guarded(self._before_module)),
                       hook_after_modules(self._guarded(self._after_module)),
                       register_optimizer_step_pre_hook(self._guarded(self._before_step)),
                       register_optimizer_step_post_hook(self._guarded(self._after_step))]

    def close(self):
        for hook in self._hooks:
            hook.remove()

    def _guarded(self, hook):
        """The hook as the script gets to see it: it never raises and never changes anything. After a fault nothing is
        watched any more; what was seen is let go, because it is not complete."""
        def safe(*args, **kwargs):
            if self.fault:
                return
            try:
                hook(*args, **kwargs)
            except Exception as exc:
                place = traceback.extract_tb(exc.__traceback__)[-1]
                words = (str(exc).splitlines() or [""])[0]
                self.fault = f"{type(exc).__name__}: {words} ({os.path.basename(place.filename)}, line {place.lineno})"
                self.steps, self._current = [], []
        return safe

    def _before_module(self, module, args):
        if not torch.is_grad_enabled():
            return  # an evaluation, not training
        self.used.add(id(module))
        if self.model is None and any(name.endswith("embed_tokens") for name, _ in module.named_modules()):
            self.model = module
            # On the CPU, so that a check needs no more GPU memory than the script itself.
            self.start = {name: p.detach().to("cpu", copy=True) for name, p in module.named_parameters()}
        if self.model is not None and isinstance(module, torch.nn.Dropout) and module.training and module.p > 0:
            self.dropout = max(self.dropout, module.p)

    def _after_module(self, module, args, kwargs, output):
        if not torch.is_grad_enabled() or self.model is None:
            return
        layer_input = args[0] if args else kwargs.get("input")
        if isinstance(module, torch.nn.Embedding) and module.num_embeddings > MIN_VOCABULARY and layer_input.dim() == 2:
            self._current.append(Forward(layer_input.detach().to("cpu", copy=True)))
            self._vocabulary = module.num_embeddings
        if not self._current:
            return
        forward = self._current[-1]
        if hasattr(module, "embed_tokens"):
            self._watch_hidden_state(module, kwargs, output, forward)
        if isinstance(module, torch.nn.Linear) and module.out_features == self._vocabulary and output.requires_grad:
            self._watch_scores(layer_input, output, forward)
        returned = getattr(output, "logits", None)
        if (torch.is_tensor(returned) and returned.requires_grad and returned.dim() > 1
                and returned.shape[-1] == self._vocabulary):
            self._watch_returned_scores(returned, forward)

    def _on_gradient(self, tensor, read):
        """Calls read(gradient) when the backward pass reaches this tensor."""
        def reached(gradient):
            self._backward_begins()
            read(gradient)
        tensor.register_hook(self._guarded(reached))

    def _backward_begins(self):
        """The first gradient since the last step is on its way. It has not got into the layers yet: what they hold now
        is left over from the step before. (The score layer, whose weights can be the word vectors, comes earlier.)"""
        if self._backward_began:
            return
        self._backward_began = True
        inside = [p for name, p in self.model.named_parameters()
                  if "embed_tokens" not in name and "lm_head" not in name]
        if self.steps and any(p.grad is not None and bool(p.grad.any()) for p in inside):
            self.kept_gradients += 1

    def _watch_hidden_state(self, module, kwargs, output, forward):
        hidden = output[0] if isinstance(output, tuple) else getattr(output, "last_hidden_state", None)
        if hidden is None:
            return
        forward.hidden = hidden.detach()
        mask = kwargs.get("attention_mask")  # some models hand over one mask per kind of layer, in a dict
        forward.mask = mask.detach().cpu() if torch.is_tensor(mask) and mask.dim() == 2 else None

        def read(gradient):
            if forward.want is None:  # no scores were seen: the trainer has a loss that contains the score layer
                self._read_hidden_gradient(gradient, forward, module)
        if hidden.requires_grad:
            self._on_gradient(hidden, read)

    def _watch_scores(self, layer_input, scores, forward):
        shape = forward.ids.shape
        every_place = scores.dim() == 3 and scores.shape[1] == shape[1]
        if not every_place and forward.hidden is None:
            return
        places = None if every_place else find_places(layer_input.detach(), forward.hidden)
        forward.want, forward.weight, forward.prob = empty_tables(shape)
        forward.places, forward.scores = places, weakref.ref(scores)
        scores_seen = scores.detach()

        def read(gradient):
            if forward.source != RETURNED:
                read_score_gradient(gradient, scores_seen, places, forward)
                forward.source = LAYER
        self._on_gradient(scores, read)

    def _watch_returned_scores(self, scores, forward):
        """Some models still cap or scale the scores after the score layer. The loss is made of the scores they return,
        so if a gradient reaches those, it counts, and the one that reaches the score layer afterwards does not."""
        if scores is forward.scores():
            return  # nothing happened to them, or an outer model hands on what an inner one returned
        shape = forward.ids.shape
        every_place = scores.dim() == 3 and scores.shape[1] == shape[1]
        if not every_place and (forward.places is None or len(forward.places) != scores.shape[:-1].numel()):
            return
        places = None if every_place else forward.places
        forward.scores = weakref.ref(scores)
        scores_seen = scores.detach()

        def read(gradient):
            if forward.source != RETURNED:
                forward.want, forward.weight, forward.prob = empty_tables(shape)
                read_score_gradient(gradient, scores_seen, places, forward)
                forward.source = RETURNED
        self._on_gradient(scores, read)

    @torch.no_grad()
    def _read_hidden_gradient(self, gradient, forward, base):
        """Some trainers never show the scores. The gradient on the last hidden state is weight x (mean word vector -
        vector of the trained word), so the trained word is the one whose vector points exactly that way."""
        score_layer = next((m.lm_head for m in self.model.modules() if hasattr(m, "lm_head")), base.embed_tokens)
        vectors = WordVectors(score_layer.weight.detach())
        sizes = torch.cat([rows.float().norm(dim=1) for rows in in_rows(gradient, PIECE)])
        want, weight, prob = empty_tables((len(sizes),))
        for part in sizes.nonzero()[:, 0].split(max(1, min(256, PIECE // len(vectors)))):
            place = part // gradient.shape[1], part % gradient.shape[1]  # which sequence, and where in it
            g = gradient[place].float()
            size = sizes[part]
            p = torch.softmax(vectors.scores(forward.hidden[place].float()), -1)
            mean = vectors.mean(p)
            distance = (vectors.sizes[None] - 2 * vectors.scores(mean) + (mean ** 2).sum(1)[:, None])
            distance = distance.clamp(min=1e-12) ** .5
            cosine = ((g * mean).sum(1)[:, None] - vectors.scores(g)) / distance / size[:, None]
            best, word = cosine.max(1)
            word_weight = size / distance.gather(1, word[:, None])[:, 0]
            word_weight[best < SAME_DIRECTION] = float("nan")
            part = part.cpu()
            want[part] = word.cpu()
            weight[part] = word_weight.cpu()
            prob[part] = p.gather(1, word[:, None])[:, 0].cpu()
        shape = forward.ids.shape
        forward.want, forward.weight, forward.prob = want.reshape(shape), weight.reshape(shape), prob.reshape(shape)
        forward.source = HIDDEN

    def _before_step(self, optimizer, args, kwargs):
        groups = [group for group in optimizer.param_groups if len(group["params"]) > 0]
        weights = [p for group in groups for p in group["params"]]
        self.optimized |= {id(p) for p in weights}
        self.rates.append([float(group["lr"]) for group in optimizer.param_groups])
        self.weight_decays |= {group.get("weight_decay", 0) for group in groups}
        self.gradient_sizes.append(sum(squared_size(p.grad) for p in weights if p.grad is not None) ** .5)

    def _after_step(self, optimizer, args, kwargs):
        seen = [forward for forward in self._current if forward.want is not None]
        for forward in seen:
            forward.hidden = None
        self.steps.append(seen)
        self._current, self._backward_began = [], False


class WordVectors:
    """The vectors of the score layer in full precision, a piece at a time: all at once can be gigabytes."""
    def __init__(self, vectors):
        self._pieces = vectors.split(max(1, PIECE // vectors.shape[1]))
        self.sizes = torch.cat([(piece.float() ** 2).sum(1) for piece in self._pieces])

    def __len__(self):
        return len(self.sizes)

    def scores(self, states):
        """How well every word fits each of these states."""
        return torch.cat([states @ piece.float().T for piece in self._pieces], 1)

    def mean(self, shares):
        """The mixture of all vectors with these shares."""
        parts = shares.split([len(piece) for piece in self._pieces], 1)
        return sum(part @ piece.float() for part, piece in zip(parts, self._pieces))


def in_rows(tensor, numbers):
    """The rows of a tensor (its last dimension) in pieces of at most so many numbers. Never a copy, also not of a slice
    such as scores[:, :-1], which has gaps in memory."""
    if tensor.dim() > 2:
        for part in tensor:
            yield from in_rows(part, numbers)
    else:
        yield from tensor.reshape(-1, tensor.shape[-1]).split(max(1, numbers // tensor.shape[-1]))


def squared_size(gradient):
    return sum(float(piece.float().norm()) ** 2 for piece in gradient.reshape(-1).split(PIECE))


def empty_tables(shape):
    """want, weight and prob of a Forward. The script may have changed PyTorch's default device and type: name them."""
    want = torch.full(shape, -1, dtype=torch.int64, device="cpu")
    return want, *(torch.zeros(shape, dtype=torch.float32, device="cpu") for _ in range(2))


@torch.no_grad()
def read_score_gradient(gradient, scores, places, forward):
    """Fills the tables of a Forward. places: where in the batch the rows of scores belong; None: they are all there."""
    if places is None:
        places = torch.arange(gradient.shape[:-1].numel(), device="cpu")
    begin = 0
    for g, s in zip(in_rows(gradient, PIECE), in_rows(scores, PIECE)):
        some = places[begin:begin + len(g)]
        begin += len(g)
        lowest, word = g.float().min(-1)
        prob = torch.softmax(s.float(), -1).gather(1, word[:, None])[:, 0]
        trained = lowest < 0
        weight = torch.where(trained, -lowest / (1 - prob).clamp(min=1e-6), torch.zeros_like(lowest))
        weight[trained & (prob > CERTAIN_WORD)] = float("nan")
        want = torch.where(trained, word, torch.full_like(word, -1))
        for table, values in ((forward.want, want), (forward.weight, weight), (forward.prob, prob)):
            table.reshape(-1)[some] = values.to(table.dtype).cpu()


def find_places(some, hidden):
    """Some scripts work out scores for the trained places only. Which places of the batch are they? The same hidden
    state gives the same fingerprint."""
    def fingerprints(states):
        first = states.reshape(-1, states.shape[-1])[:, :8].double().cpu()
        return (first * torch.arange(1, 9, device="cpu")).sum(1).tolist()
    place = {}
    for i, fingerprint in enumerate(fingerprints(hidden)):
        place.setdefault(fingerprint, i)
    return torch.tensor([place.get(fingerprint, 0) for fingerprint in fingerprints(some)], device="cpu")


def step_weight(step):
    """What the weights of all trained words of one optimizer step add up to. A right mean loss gives 1.
    Words without a measurable weight are taken to count like the others of their micro batch. None: a micro batch has
    not a single word that can be measured."""
    total = 0.0
    for forward in step:
        measured, trained = forward.measured(), int(forward.trained().sum())
        if measured.any():
            total += float(forward.weight[measured].mean()) * trained
        elif trained:
            return None
    return total


def unevenness(steps):
    """Does every trained word of one optimizer step count the same? Returns the worst case in words, or "" if they do
    in most steps. The usual cause: a micro batch with few words weighs as much as one with many."""
    uneven_steps, worst, example = 0, 1.0, ""
    for step in steps:
        micro_batches = []
        for forward in step:
            measured = forward.measured()
            if measured.sum() >= 5:
                micro_batches.append((float(forward.weight[measured].median()), int(forward.trained().sum())))
        if len(micro_batches) < 2:
            continue
        heavy, heavy_words = max(micro_batches)
        light, light_words = min(micro_batches)
        uneven_steps += heavy > 1.1 * light
        ratio = heavy / max(light, 1e-12)
        if ratio > worst:
            worst = ratio
            example = (f"in one optimizer step a word of the micro batch with {heavy_words} trained words counts "
                       f"{ratio:.2f} times as much as a word of the one with {light_words}")
    return example if uneven_steps > 0.5 * len(steps) else ""


def usual_micro_batches(steps):
    """How many passes of the model most optimizer steps are made of."""
    return Counter(len(step) for step in steps).most_common(1)[0][0]


def moved_weights(watch):
    """({name: weight} now, names of those that changed since the first pass)."""
    now = dict(watch.model.named_parameters())
    moved = {name for name, p in now.items()
             if name in watch.start and not torch.equal(p.detach().cpu(), watch.start[name])}
    return now, moved


def adapter_problems(watch, targets):
    """For a job that trains LoRA adapters: (what is wrong with the adapters, what is wrong outside them)."""
    now, moved = moved_weights(watch)
    adapter = [name for name in now if "lora_" in name]
    still = [name for name in adapter if name not in moved]
    outside = [name for name in now if name in moved and "lora_" not in name]
    problems = []
    if not adapter and not moved:
        problems.append("the job wants LoRA, but the model has no LoRA weights at the first step")
    if still:
        if any(id(now[name]) not in watch.optimized for name in still):
            why = "not given to the optimizer"
        elif any(not now[name].requires_grad for name in still):
            why = "frozen"
        else:
            why = "no gradient reaches them"
        problems.append(f"{len(still)} of {len(adapter)} LoRA weights never move ({why}), for example {still[0]}")
    if adapter:
        bare = [layer for layer, _ in watch.model.named_modules() if layer.split(".")[-1] in targets
                and not any(name.startswith(layer + ".") for name in adapter)]
        if bare:
            problems.append(f"{len(bare)} wanted layers have no adapter, for example {bare[0]}")
    if outside:
        return problems, [f"{len(outside)} weights outside the adapter are changed, for example {outside[0]}"]
    return problems, []


def weight_problems(watch, frozen):
    """For a job that trains the model itself: weights that should move and do not, or the other way round."""
    now, moved = moved_weights(watch)

    def is_frozen(name):  # the first model seen may be the inner one, whose names lack the "model." in front
        return any("." + prefix in f".model.{name}." for prefix in frozen)
    unused = {f"{part}.{name}" if part else name  # parts that no text ever reaches, such as an image tower
              for part, module in watch.model.named_modules() if id(module) not in watch.used
              for name, _ in module.named_parameters(recurse=False)}
    still = [name for name in now if name not in moved and not is_frozen(name) and name not in unused]
    changed = [name for name in now if name in moved and is_frozen(name)]
    problems = []
    if still:
        problems.append(f"{len(still)} of {len(now)} weights never move, for example {still[0]}")
    if changed:
        problems.append(f"{len(changed)} weights that should be frozen are changed, for example {changed[0]}")
    return problems


def wanted_rates(job):
    """The learning rate of every step as the job wants it, and of two more, from the same library most scripts use."""
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=job["lr"])
    schedule = get_scheduler(job["schedule"], optimizer, num_warmup_steps=job["warmup"],
                             num_training_steps=job["steps"])
    rates = []
    for _ in range(job["steps"] + 2):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        schedule.step()
    return rates


def released_model(name):
    """The released model in full precision."""
    try:
        return AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
    except TypeError:  # transformers before 4.56
        return AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).eval()


@torch.no_grad()
def misleading_sources(model, ids):
    """The places where the gradient tells the wrong weight with this model, because the scores are still changed behind
    them (a cap, a scale): a set of LAYER and HIDDEN. Found by letting the released model score a few words."""
    seen = {}

    def look(module, args, kwargs, output):
        if isinstance(module, torch.nn.Linear) and "hidden" in seen:
            seen["layer"], seen["scores"] = module, output  # the last one is the score layer
        elif hasattr(module, "embed_tokens"):
            seen["hidden"] = output[0] if isinstance(output, tuple) else getattr(output, "last_hidden_state", None)

    hook = hook_after_modules(look)
    try:
        returned = model(input_ids=torch.tensor([ids], device=model.device)).logits.float()
    finally:
        hook.remove()

    def same(scores):
        return scores.shape == returned.shape and torch.allclose(scores.float(), returned, rtol=1e-3, atol=1e-3)

    if "layer" not in seen or seen["scores"].shape != returned.shape:
        return set()
    wrong = set() if same(seen["scores"]) else {LAYER}
    if seen["hidden"] is not None and not same(seen["hidden"].float() @ seen["layer"].weight.float().T):
        wrong.add(HIDDEN)
    return wrong


@torch.no_grad()
def gap_to_released_model(step, model, row_start):
    """The first step once more through the released model, each sequence alone: how far apart are the probabilities of
    the trained words, on average? None if there is no word to compare. row_start: the tokens every row begins with, if
    rows share a sequence; else None."""
    gaps = []
    for forward in step:
        clear = forward.clear().tolist()
        for b, ids in enumerate(forward.ids.tolist()):
            mask = [1] * len(ids) if forward.mask is None else forward.mask[b].tolist()
            real = [t for t in range(len(ids)) if mask[t]]
            cuts = [0]
            if row_start:
                cuts += [k for k in range(1, len(real)) if [ids[t] for t in real[k:k + len(row_start)]] == row_start]
            for begin, end in zip(cuts, cuts[1:] + [len(real)]):
                places = real[begin:end]
                scores = model(input_ids=torch.tensor([[ids[t] for t in places]], device=model.device)).logits[0]
                for k, t in enumerate(places):
                    if clear[b][t]:
                        prob = torch.softmax(scores[k].float(), -1)[forward.want[b, t]]
                        gaps.append(abs(float(prob) - float(forward.prob[b, t])))
    return sum(gaps) / len(gaps) if gaps else None
