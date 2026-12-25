"""noona run --eyetest: what can this model actually see? Loaded into the user's own program, next to its PyTorch.

The method is one rule: change part of the input, run the model again, and see which outputs move. An output that moves
proves that the changed part reaches it. An output that stays bit for bit the same, with everything in that part replaced,
shows that it did not reach it in that try. No guess about the architecture, no reading of masks.

Moving in the last bits only may be rounding: a mixture-of-experts model groups tokens differently when another token
changes, and no information passes. It may also be a weak leak. A copy of the model in double precision decides: there
rounding all but vanishes and a leak stays. "Never reaches" is only said when not one bit moved.

It looks once at each of the first models a program calls, with at most ROWS rows of a real batch: at the first call, or in
training at call TRAINING_CALL, because many models start with layers at zero that let nothing through yet.
Random state, buffers (batch norm averages) and gradients are left as they were.
"""
import atexit
import copy
import json
import os
import sys

FILE = "eyetest.jsonl"  # in the job's folder: one line per model that was looked at
ROWS, MODELS, TRIES, TRAINING_CALL = 4, 2, 3, 10
LARGEST_COPY = 2 ** 31  # bytes of a model that is copied to settle a doubt


class Eye:
    """run(x) -> the model's outputs as one tensor whose first dimension is the row."""
    def __init__(self, torch, call, x, precision=1.2e-7, exact=lambda: None):
        self.torch, self.call, self.x, self.runs = torch, call, x, 0
        self.random = torch.Generator().manual_seed(0)
        self.exact = exact  # () -> the same call on a copy in double precision, or None
        self.weak = self.unsure = 0.0  # the largest move that needed the copy, and of those the largest still undecided
        self.base = self.run(x)
        again = self.run(x)
        # A model that is not repeatable moves by itself. Only a clearly larger move is then a sign.
        self.noise = float((self.base - again).abs().max()) if self.base.numel() else 0.0
        self.scale = float(self.base[self.base.isfinite()].std(correction=0))
        self.rounding = 64 * precision * self.scale

    def run(self, x):
        self.runs += 1
        return self.call(x)

    def moved(self, x, any_bit=False):
        """Which output numbers move when the input is x, by more than rounding or (any_bit) at all: a bool tensor."""
        out, base = self.run(x), self.base
        differs = ~((out == base) | (out.isnan() & base.isnan()))
        least = 10 * self.noise if any_bit else max(10 * self.noise, self.rounding)
        return differs if least == 0 else differs & ~((out - base).abs() <= least)

    def leaks(self, where, places):
        """Which of the answers in `places` (bool, one per output number) take something from the input in `where`."""
        x = self.other(where)
        out, base = self.run(x), self.base
        change = (out - base).abs().nan_to_num(posinf=0)
        change = torch_where(self.torch, places, change)
        clear = change > max(10 * self.noise, self.rounding)
        faint = change > 10 * self.noise
        largest = float(change.max())
        if not bool(faint.any()) or largest > 0.01 * self.scale:  # nothing moved, or far more than rounding ever does
            return clear
        run = self.exact()
        if run is None:
            self.unsure = max(self.unsure, largest)
            return clear
        real = torch_where(self.torch, places, (run(x) - run(self.x)).abs().nan_to_num(posinf=0))
        real = real > 1e-10 * self.scale
        if bool(real.any()):
            self.weak = max(self.weak, largest)
        return real

    def other(self, where):
        """The input with every entry in `where` replaced by a different one that occurs in this batch."""
        torch, x = self.torch, self.x
        if not x.is_floating_point():  # another token of this batch, never the same one again
            known, at = x.unique(return_inverse=True)
            step = torch.randint(1, max(2, len(known)), x.shape, generator=self.random).to(x.device)
            pick = known[(at + step) % len(known)] if len(known) > 1 else torch.where(x > 0, x - 1, x + 1)
        else:
            flat = x.reshape(-1)
            pick = flat[torch.randint(flat.numel(), (x.numel(),), generator=self.random).to(x.device)].reshape(x.shape)
            spread = x.std() if x.numel() > 1 and float(x.std()) > 0 else torch.ones((), device=x.device, dtype=x.dtype)
            pick = pick + spread * torch.randn(x.shape, generator=self.random).to(x.device, x.dtype)
        return torch.where(where, pick.to(x.dtype), x)


def torch_where(torch, places, change):
    return torch.where(places, change, torch.zeros_like(change))


def finding(kind, level, text, **facts):
    """level: "problem" (wrong unless wanted), "waste", or "fact"."""
    return dict(kind=kind, level=level, text=text, **facts)


def neighbours(eye, training):
    """Does one row of the batch change another row's answer?"""
    torch, x = eye.torch, eye.x
    if len(x) < 2 or len(eye.base) != len(x):
        return []
    where = torch.zeros_like(x, dtype=torch.bool)
    where[0] = True
    others = torch.ones_like(eye.base, dtype=torch.bool)
    others[0] = False
    rows = eye.leaks(where, others)[1:].reshape(len(x) - 1, -1).any(1)
    if not bool(rows.any()):
        return [finding("neighbours", "fact", "Rows of a batch do not affect each other.")]
    why = " Normal for batch norm while training." if training else ""
    return [finding("neighbours", "fact" if training else "problem",
                    "The answer for one row depends on which other rows are in its batch: replacing row 1 changed "
                    f"{int(rows.sum())} of the {len(rows)} others.{why}")]


def text_checks(eye, masks):
    torch, x, found = eye.torch, eye.x, []
    length = x.shape[1]
    column = torch.arange(length, device=x.device).expand_as(x)
    real = masks.get("attention_mask")
    real = torch.ones_like(x, dtype=torch.bool) if real is None else real.bool()
    per_place = eye.base.dim() >= 3 and eye.base.shape[1] == length  # an answer at every position

    def answers(moved):  # rows x positions
        return moved.reshape(*x.shape, -1).any(2)

    def at(places):  # rows x positions -> every number of the answers there
        return places.reshape(*x.shape, *[1] * (eye.base.dim() - 2)).expand_as(eye.base)

    if not bool(real.all()):
        reached = eye.leaks(~real, at(real) if per_place else torch.ones_like(eye.base, dtype=torch.bool))
        found.append(finding("padding", "problem", "Padding is not ignored: other tokens behind the mask changed the real "
                             "answers.") if bool(reached.any()) else
                     finding("padding", "fact", "Padding is ignored: other tokens behind the mask change no real answer."))
        found.append(finding("padding share", "waste" if float(real.float().mean()) < 0.7 else "fact",
                             f"{100 * float((~real).float().mean()):.0f}% of the token places in this batch are padding.",
                             share=float((~real).float().mean())))
    if not per_place:
        moved = [bool(eye.moved(eye.other((column < length // 2) & real), any_bit=True).any()),
                 bool(eye.moved(eye.other((column >= length // 2) & real), any_bit=True).any())]
        for seen, half in zip(moved, ("first", "second")):
            if not seen:
                found.append(finding("blind half", "problem", f"The {half} half of the text never reaches the answer."))
        return found

    ahead, worst = set(), None
    cuts = sorted({max(1, min(length - 1, length * part // 8)) for part in (1, 2, 4, 6, 7)} | {1, length - 1})
    for cut in cuts if length > 1 else ():
        early = answers(eye.leaks(column >= cut, at(column < cut)))
        if bool(early.any()):
            ahead.add(cut)
            worst = worst or (cut, int(column[early].max()))
    if length > 1:
        if ahead:
            found.append(finding("future", "problem",
                                 f"The model sees the future: changing only the tokens from place {worst[0]} on changed the answer "
                                 f"at place {worst[1]}. Right for a model that fills gaps (BERT); if yours predicts the "
                                 "next token, it can copy the answer, and its loss cannot be trusted.", tried=len(cuts)))
        else:
            found.append(finding("future", "fact", f"No answer changed when later tokens did ({len(cuts)} cuts tried).",
                                 tried=len(cuts)))

    starts = masks.get("position_ids")
    if starts is not None and starts.shape == x.shape:
        document = ((starts == 0) & real).long().cumsum(1) * real  # 0: padding
        if int(document.max()) > 1:
            first = document == 1
            leak = eye.leaks(first, at(document > 1)) | eye.leaks(document > 1, at(first))
            found.append(finding("documents", "problem", "Packed documents are not separate: changing one changed "
                                 "answers in another.") if bool(leak.any()) else
                         finding("documents", "fact", "Packed documents are separate: changing the first changed no later one, and the other way round."))
            return found  # how far back it looks would only find the document's own start

    # How far back does the last answer look? Everything further back than `far` is replaced at once.
    last = torch.where(real, column, torch.zeros_like(column)).max(1).values

    def seen_beyond(far):
        where = (column < (last[:, None] - far)) & real
        for _ in range(TRIES):
            if bool(eye.leaks(where, at(column == last[:, None])).any()):
                return True
        return False
    longest = int(last.max())
    if longest >= 2 and not seen_beyond(0):
        found.append(finding("reach", "problem", "The last answer does not depend on any earlier token.", reach=0))
    elif longest >= 2 and not seen_beyond(longest - 1):
        low, high = 0, longest - 1  # sees beyond low, not beyond high
        while high - low > 1:
            middle = (low + high) // 2
            low, high = (middle, high) if seen_beyond(middle) else (low, middle)
        found.append(finding("reach", "problem", f"The last answer looks back only {high} tokens of {longest}: replacing "
                             f"everything before that changed nothing beyond rounding ({TRIES} tries).", reach=high))
    elif longest >= 2:
        found.append(finding("reach", "fact", f"The last answer sees all the way back to the first token ({longest} back).",
                             reach=longest))
    return found


def image_checks(eye, gradient):
    torch, x, found = eye.torch, eye.x, []
    names = {1: ["grey"], 3: ["1st", "2nd", "3rd"]}.get(x.shape[1], [str(i + 1) for i in range(x.shape[1])])
    blind = []
    for channel in range(min(x.shape[1], 16)):
        where = torch.zeros_like(x, dtype=torch.bool)
        where[:, channel] = True
        if not bool(eye.moved(eye.other(where), any_bit=True).any()):
            blind.append(channel)
    if blind:
        found.append(finding("channels", "problem", f"Channels that never reach the answer: {', '.join(names[c] for c in blind)} "
                             f"of {x.shape[1]}."))
    # Which pixels have no pull on any answer? The gradient suggests them; replacing all of them at once is the proof.
    dead, share = None, 0.0
    for round_ in range(12):  # other images too: a pixel that lost a maximum here may win it elsewhere
        slope = gradient(x if round_ == 0 else eye.other(torch.ones_like(x, dtype=torch.bool)))
        if slope is None:
            return found + [finding("pixels", "fact", "Not checked which pixels count: this model gives no gradient for its input.")]
        unseen = (slope == 0).all(1, keepdim=True).all(0, keepdim=True)
        dead = unseen if dead is None else dead & unseen
        share = float(dead.float().mean())
        if share == 0:
            return found + [finding("pixels", "fact", "Every pixel can change the answer.", share=0.0)]
        if round_ >= 2 and not any(bool(eye.moved(eye.other(dead.expand_as(x)), any_bit=True).any()) for _ in range(TRIES)):
            break
    else:
        return found + [finding("pixels", "fact", "Every part of the image can matter.", share=0.0)]
    alive = ~dead[0, 0]
    rows, columns = alive.any(1).nonzero(), alive.any(0).nonzero()
    top, bottom, left, right = int(rows[0]), int(rows[-1]) + 1, int(columns[0]), int(columns[-1]) + 1
    inside = 1 - float(alive[top:bottom, left:right].float().mean())
    height, width = alive.shape
    where = []
    if (bottom - top) * (right - left) < 0.97 * height * width:
        where.append(f"only the area {right - left} x {bottom - top} of {width} x {height} is used")
    if inside > 0.001:
        where.append(f"{100 * inside:.0f}% of the pixels {'inside it ' if where else ''}are skipped in between, "
                     "as a resize without antialiasing or a stride wider than its kernel does")
    found.append(finding("pixels", "waste" if share >= 0.02 else "fact",
                         f"{100 * share:.0f}% of the pixels you load do not reach the answer: {'; '.join(where)}. Replacing "
                         f"all of them at once left every output bit the same ({TRIES} tries).", share=share, map=eye_chart(torch, alive)))
    return found


def eye_chart(torch, alive, wide=32):
    """The share of pixels that count, drawn: full block all, blank none."""
    high = max(1, round(wide * alive.shape[0] / alive.shape[1] / 2))
    small = torch.nn.functional.adaptive_avg_pool2d(alive[None, None].float(), (min(high, alive.shape[0]), min(wide, alive.shape[1])))[0, 0]
    return ["".join(" ░▒▓█"[0 if v == 0 else min(4, 1 + int(float(v) * 3.999))] for v in row) for row in small.tolist()]


def tensor_of(torch, output):
    """The answers inside whatever a model returns: a tensor, a tuple, a dict, a Hugging Face output."""
    for name in ("logits", "last_hidden_state", "sample"):
        value = output.get(name) if isinstance(output, dict) else getattr(output, name, None)
        if torch.is_tensor(value):
            return value
    if torch.is_tensor(output):
        return output
    values = output.values() if isinstance(output, dict) else output if isinstance(output, (tuple, list)) else ()
    return next((v for v in values if torch.is_tensor(v) and v.is_floating_point() and v.dim() > 0), None)


def kind_of(torch, x):
    if not torch.is_tensor(x) or len(x) == 0:
        return None
    if x.dtype in (torch.long, torch.int) and x.dim() == 2 and x.shape[1] >= 2:
        return "text"
    if x.is_floating_point() and x.dim() == 4 and x.shape[1] <= 64 and min(x.shape[2:]) >= 8:
        return "image"
    return None


def look(torch, model, args, kwargs):
    """The whole eye test on one call of a model. Returns the report, or None when the input is neither text nor image."""
    name = next((k for k in ("input_ids", "pixel_values", "x", "input", "inputs", "images") if kind_of(torch, kwargs.get(k))), None)
    x = kwargs[name] if name else args[0] if args else None
    kind = kind_of(torch, x)
    if kind is None:
        return None
    rows = len(x)

    def cut(value):  # the same few rows of everything that has a row per input row
        return value[:ROWS].clone() if torch.is_tensor(value) and value.dim() > 0 and len(value) == rows else value
    kept = {k: cut(v) for k, v in kwargs.items() if k not in (name, "labels")}
    rest = [cut(v) for v in args[0 if name else 1:]]
    if kwargs.get("use_cache"):
        kept["use_cache"] = False
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []  # manual_seed below sets them all
    model = getattr(model, "module", model) if type(model).__name__ == "DistributedDataParallel" else model  # its extra steps talk to others
    # The coarsest kind of number in play decides how large mere rounding can be.
    coarse = [torch.finfo(p.dtype).eps for p in model.parameters() if p.is_floating_point()]
    if torch.is_autocast_enabled(x.device.type):
        coarse.append(torch.finfo(torch.get_autocast_dtype(x.device.type)).eps)
    # What a mere run can change: buffers (batch norm averages), and word vectors that are cut to a largest length.
    fragile = [*model.buffers(), *(m.weight for m in model.modules() if getattr(m, "max_norm", None) is not None)]
    saved = [(tensor, tensor.detach().clone()) for tensor in fragile]

    def call(value):
        with torch.random.fork_rng(devices=devices):  # the same dice for every run: dropout drops the same places
            torch.manual_seed(0)
            out = model(*([] if name else [value]), *rest, **kept, **({name: value} if name else {}))
        out = tensor_of(torch, out)
        if out is not None and out.is_floating_point():
            coarse.append(torch.finfo(out.dtype).eps)
        if out is None or not len(out):
            raise ValueError("the model returns no tensor of answers")
        return out

    def restore():
        with torch.no_grad():
            for tensor, before in saved:
                if not torch.equal(tensor, before):
                    tensor.copy_(before)

    def plain(value):
        try:
            with torch.no_grad():
                return call(value).detach().float()
        finally:
            restore()

    def gradient(value):
        try:
            with torch.enable_grad():
                value = value.detach().clone().requires_grad_()
                out = call(value)
                if not out.requires_grad:
                    return None
                weights = torch.randn(out.shape, generator=eye.random).to(out.device, out.dtype)
                return torch.autograd.grad((out * weights).sum(), value, allow_unused=True)[0]
        finally:
            restore()
    x = x[:ROWS].detach().clone()  # a copy: a model that writes into its input must not spoil the batch
    plain(x)  # fills coarse with the kind of number the answers have
    copies = []

    def exact():
        """Only asked for in doubt. Needs up to four times the model's memory for a moment, so not for a large model."""
        if not copies:
            weight = sum(t.numel() * t.element_size() for t in (*model.parameters(), *model.buffers()))
            try:
                if weight > LARGEST_COPY:
                    raise MemoryError
                double = copy.deepcopy(model).double()
                more = [v.double() if torch.is_tensor(v) and v.is_floating_point() else v for v in rest]

                def run(value):
                    with torch.no_grad(), torch.random.fork_rng(devices=devices), torch.autocast(x.device.type, enabled=False):
                        torch.manual_seed(0)
                        up = {k: v.double() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in kept.items()}
                        value = value.double() if value.is_floating_point() else value
                        return tensor_of(torch, double(*([] if name else [value]), *more, **up,
                                                       **({name: value} if name else {}))).double()
                run(x)
                copies.append(run)
            except Exception:  # some layers have no double precision version
                copies.append(None)
        return copies[0]
    eye = Eye(torch, plain, x, max(coarse), exact)
    if not bool(eye.moved(eye.other(torch.ones_like(x, dtype=torch.bool)), any_bit=True).any()):
        found = [finding("no effect", "problem", "The answers do not depend on the input at all. Expected only from a fresh model "
                         "whose last layer starts at zero.")]
    else:
        found = text_checks(eye, {k: v for k, v in kept.items() if torch.is_tensor(v) and v.shape == eye.x.shape}) \
            if kind == "text" else image_checks(eye, gradient)
        found += neighbours(eye, model.training)
    return dict(model=type(model).__name__, kind=kind, input=[rows, *x.shape[1:]], rows=len(eye.x), training=model.training,
                runs=eye.runs, repeatable=eye.noise == 0, noise=eye.noise, weak=eye.weak, unsure=eye.unsure, findings=found)


def show(report):
    if "error" in report:
        return [f"{report['model']} could not be examined: {report['error']}"]
    sign = dict(problem="!!", waste=" $", fact="ok")
    lines = [f"What {report['model']} sees ({report['kind']}, input {' x '.join(map(str, report['input']))}, "
             f"{'training' if report['training'] else 'evaluation'} mode, {report['runs']} extra runs of {report['rows']} rows)"]
    for item in sorted(report["findings"], key=lambda f: ("problem", "waste", "fact").index(f["level"])):
        lines.append(f"{sign[item['level']]} {item['text']}")
        lines += ["     |" + row + "|" for row in item.get("map", [])]
    if report["weak"]:
        lines.append(f"   That influence is tiny here (up to {report['weak']:.1g}), but it stays in double precision, so it is not "
                     "rounding. Other weights or longer inputs can make it larger.")
    if report["unsure"]:
        lines.append(f"   Undecided: some answers that should not move did by up to {report['unsure']:.1g}. That is as small as "
                     "rounding here, and the model could not be checked in double precision.")
    if not report["repeatable"]:
        lines.append(f"   This model does not repeat itself exactly (up to {report['noise']:.2g}); smaller changes are not reported.")
    return lines


def install(torch):
    """Looks at the first call of each of the first MODELS models that take text or images, then takes itself out."""
    module_class, seen, busy, calls = torch.nn.Module, set(), [], {}
    original = module_class.__call__

    def __call__(self, *args, **kwargs):
        # busy: inside a model that was looked at, its layers are not models of their own
        if busy or len(seen) >= MODELS or id(self) in seen or next(self.children(), None) is None \
                or next(self.parameters(), None) is None:
            return original(self, *args, **kwargs)
        if self.training and torch.is_grad_enabled():
            calls[id(self)] = calls.get(id(self), 0) + 1
            if calls[id(self)] < TRAINING_CALL:
                return original(self, *args, **kwargs)
        busy.append(self)
        try:
            examined = examine(torch, self, args, kwargs)
            if examined:
                seen.add(id(self))
                if len(seen) == MODELS and module_class.__call__ is __call__:
                    module_class.__call__ = original
                return original(self, *args, **kwargs)
        finally:
            busy.pop()
        return original(self, *args, **kwargs)
    module_class.__call__ = __call__

    def goodbye():
        if calls and not seen:
            print(f"[eyetest] No report: training ended before call {TRAINING_CALL} of the model, when it would have looked.",
                  file=sys.stderr, flush=True)
    atexit.register(goodbye)


def read(path):
    with open(path) as stream:
        return [json.loads(line) for line in stream]


def status(reports):
    """3 a problem was seen, 4 nothing could be looked at, 0 else."""
    if any(finding["level"] == "problem" for report in reports for finding in report["findings"]):
        return 3
    return 4 if all("error" in report for report in reports) else 0


def tell(reports):
    return [line for report in reports for line in show(report)]


def examine(torch, model, args, kwargs):
    from noona_budget import within_budget
    try:
        with within_budget(torch):
            report = look(torch, model, args, kwargs)
        if report is None:
            return False
        text = show(report)
    except Exception as exc:  # the user's program goes on, whatever happens here
        report = dict(model=type(model).__name__, error=f"{type(exc).__name__}: {exc}"[:300], findings=[])
        text = show(report)
    try:
        print("\n".join("[eyetest] " + line for line in text), file=sys.stderr, flush=True)
        folder = os.path.join(os.environ.get("NOONA_HOME", ""), "jobs", os.environ.get("NOONA_JOB_ID", "-"))
        if os.path.isdir(folder):
            with open(os.path.join(folder, FILE), "a") as stream:
                stream.write(json.dumps(report) + "\n")
    except (OSError, UnicodeError):
        pass
    return True
