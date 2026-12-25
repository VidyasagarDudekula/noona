"""gpuq dial: a fine-tune got better at one thing and lost another. Turn it down until the lost ability is back.

Every changed weight is moved the same part of the way back to the version before the fine-tune, in ten steps. For a
merged LoRA adapter that is the same as scaling the adapter. The strength is chosen on every second question; the
numbers that are reported come from the other questions, which had no say in the choice.
"""
from pathlib import Path

from . import chat

HELP = "a fine-tune broke something? Turns it down until the lost ability is back"
NEEDS = ("torch", "transformers")
COMMAND = ""
DEFAULTS = {}

STEPS = 10            # 100%, 90% ... 0%
LEAST_CHANGE = 0.1    # versions that differ by less than this on the questions give nothing to choose by
GOOD_VALUE = 0.6      # below this much of both abilities the result is no repair

DONE, NO_REPAIR, FAILED, STILL_RUNNING = 0, 3, 4, 5


def arguments(p):
    p.usage = "gpuq dial GOOD BAD TESTS.jsonl [--write DIR] --gpu-share N --gpu-gb G"
    p.add_argument("good", metavar="GOOD", help="the model before the fine-tune: a folder or a Hugging Face name")
    p.add_argument("bad", metavar="BAD", help="the fine-tuned model, same shape (merge an adapter first)")
    p.add_argument("tests", metavar="TESTS.jsonl",
                   help='questions: {"set": "lost" or "kept", "prompt": "...", "check": {"contains": "..."}}')
    p.add_argument("--write", metavar="DIR", help="save the model at the chosen strength here")


def prepare(args, find):
    questions = chat.read_lines(args.tests, chat.check_question)
    for which in ("lost", "kept"):
        count = sum(question["set"] == which for question in questions)
        if count < 2:
            raise ValueError(f'{args.tests} has {count} questions with "set": "{which}"; it needs at least 2 of each '
                             "kind (half of them choose, half of them report), and dozens to tell anything apart")
    return dict(good=chat.model_name(args.good), bad=chat.model_name(args.bad),
                tests=str(Path(args.tests).expanduser().resolve()),
                write=chat.new_folder(args.write) if args.write else None)


class Blend:
    """One running model whose weights can be set anywhere between two versions of it."""
    def __init__(self, model, good, bad):
        """good, bad: {name: weight} of the two versions."""
        self.good, self.bad = good, bad
        self.changed = {name: weight for name, weight in model.named_parameters()
                        if not (good[name] == bad[name]).all()}

    def set_strength(self, strength):
        back = 1 - strength
        for name, weight in self.changed.items():
            good, bad = self.good[name], self.bad[name]
            weight.data = (bad.float() * (1 - back) + good.float() * back).to(bad.dtype)


def split(questions):
    """(for choosing, for reporting), each {"lost": [...], "kept": [...]}: every second question of each kind."""
    choosing, reporting = {}, {}
    for which in ("lost", "kept"):
        mine = [question for question in questions if question["set"] == which]
        choosing[which], reporting[which] = mine[::2], mine[1::2]
    return choosing, reporting


def search(set_strength, measure, questions, progress=lambda table: None):
    """Tries every strength and leaves the model at the best one. measure(questions) -> share passed.
    The value of a strength is the worse of two shares: how much of the lost ability is back, how much of the new
    skill is still there. Of equally good strengths the highest is taken."""
    choosing, reporting = split(questions)
    seen, table = {}, []
    for step in range(STEPS, -1, -1):
        strength = step / STEPS
        set_strength(strength)
        seen[strength] = measure(choosing["lost"]), measure(choosing["kept"])
        table.append(dict(strength=strength, chosen_on=seen[strength],
                          old=measure(reporting["lost"]), new=measure(reporting["kept"])))
        progress(table)
    result = dict(table=table, tests={which: len(some) for which, some in reporting.items()}, strength=None, value=None)
    (good_old, good_new), (bad_old, bad_new) = seen[0.0], seen[1.0]
    if good_old - bad_old < LEAST_CHANGE or bad_new - good_new < LEAST_CHANGE:
        return dict(result, outcome="no difference")

    def value(strength):
        old, new = seen[strength]
        return min((old - bad_old) / (good_old - bad_old), (new - good_new) / (bad_new - good_new))
    best = max(seen, key=lambda strength: (value(strength), strength))
    set_strength(best)
    return dict(result, outcome="done", strength=best, value=value(best))


def load_both(spec):
    """(model, tokenizer, Blend). The memory needed is that of three copies: both versions and the blend that runs."""
    tokenizer = chat.load_tokenizer(spec["bad"])
    model = chat.load_model(spec["good"])
    other = chat.load_model(spec["bad"])
    good = {name: weight.data for name, weight in model.named_parameters()}
    bad = {name: weight.data for name, weight in other.named_parameters()}
    if {name: weight.shape for name, weight in good.items()} != {name: weight.shape for name, weight in bad.items()}:
        raise ValueError("the two models do not have the same shape, so there is nothing between them")
    return model, tokenizer, Blend(model, good, bad)


def run(spec, command, save):
    questions = chat.read_lines(spec["tests"], chat.check_question)
    report = dict(outcome="running", why="", written=None)
    try:
        model, tokenizer, blend = load_both(spec)
    except (OSError, ValueError) as exc:
        save(dict(report, outcome="failed", why=str(exc)))
        return FAILED

    def progress(table):
        row = table[-1]
        old, new = row["chosen_on"]
        print(f"strength {row['strength']:.0%}: old ability {old:.0%}, new skill {new:.0%}", flush=True)
        save(dict(report, table=table))
    result = search(blend.set_strength, lambda some: chat.pass_rate(model, tokenizer, some), questions, progress)
    report.update(result)
    save(report)
    if spec["write"] and report["outcome"] == "done":
        model.save_pretrained(spec["write"])
        tokenizer.save_pretrained(spec["write"])
        report["written"] = spec["write"]
        save(report)
    return exit_code(report)


def exit_code(report):
    if report["outcome"] == "done":
        return DONE if report["value"] >= GOOD_VALUE else NO_REPAIR
    return {"no difference": NO_REPAIR, "running": STILL_RUNNING}.get(report["outcome"], FAILED)


def final(report, job):
    report = chat.ended(report, job)
    report["exit_code"] = exit_code(report)
    return dict(report, text="\n".join(describe(report)))


def describe(report):
    """The outcome in plain words, as lines."""
    outcome, table = report["outcome"], report.get("table") or []
    if outcome == "running":
        return [f"STILL RUNNING: {len(table)} of {STEPS + 1} strengths tried."]
    if outcome == "failed":
        return [f"NO RESULT: {report['why']}", *strengths(table, None)]
    if outcome == "no difference":
        return ["NOTHING TO REPAIR: the two versions differ by less than 10 points on these questions.",
                *strengths(table, None)]
    best, tests = report["strength"], report["tests"]
    row = next(row for row in table if row["strength"] == best)
    old_range = chat.range_text(row["old"], tests["lost"])
    new_range = chat.range_text(row["new"], tests["kept"])
    lines = [f"AT {best:.0%} STRENGTH: old ability {row['old']:.0%} (95% range {old_range}), "
             f"new skill {row['new']:.0%} ({new_range})."]
    if report["value"] < GOOD_VALUE:
        lines.append("NO REPAIR: no strength keeps both. Other training data may help (gpuq sources), or a fine-tune "
                     "that only answers its own jobs (gpuq gate).")
    lines += strengths(table, best)
    lines.append(f"Measured on {tests['lost']} + {tests['kept']} questions that did not choose the strength. Nothing "
                 "is claimed about anything they do not cover: test what matters to you, above all safety, yourself.")
    if report["written"]:
        lines.append(f"The model at {best:.0%} strength: {report['written']}")
    return lines


def strengths(table, best):
    if not table:
        return []
    lines = [f"{'strength':>9}{'old ability':>14}{'new skill':>12}"]
    for row in table:
        mark = "   <- chosen" if row["strength"] == best else ""
        lines.append(f"{row['strength']:>9.0%}{row['old']:>14.0%}{row['new']:>12.0%}{mark}")
    return lines
