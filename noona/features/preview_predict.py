"""The prediction behind `noona preview`: how a new version of a program would be liked, from the log of the old one.

It needs, for each logged question, the logged answer, the reaction, and a few fresh answers of the old and the new
version. Answers that mean the same are one "group". The surer a version is of an answer, the more people tend to like
it: that is learned from the log (likes), and tells what each answer the versions now give more or less often is worth.
The logged rows themselves correct the guess, but only as far as the correction stands out from its own noise.

Needs numpy, so it is only imported inside the job.
"""
import numpy as np

FOLDS = 5
REDRAWS = 400
MOST_WEIGHT = 10.0  # one logged row never counts more than this many
UNSEEN = 0.08       # how much an answer nobody has reacted to widens the range (tuned on gsm8k, arc, csqa, nq)


def share(fresh, group, extra=0.5):
    """How often the version gives this answer. A little extra keeps what was never seen from being impossible."""
    return (fresh.count(group) + extra) / (len(fresh) + 1)


def features(old, new, group):
    """What may tell how an answer is liked: how sure each version is of it, and how sure they are in general."""
    both = old + new
    in_old, in_new = old.count(group) / len(old), new.count(group) / len(new)

    def surest(answers):
        return max(map(answers.count, answers)) / len(answers)
    return [1, in_old, in_new, (in_old + in_new) / 2 == max(map(both.count, both)) / len(both), surest(old), surest(new),
            in_old * in_new, group == "", len(set(both)) / len(both)]


def ridge_logit(X, y, strength=1.0, steps=30):
    weights = np.zeros(X.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-X @ weights))
        curve = X.T @ (X * (p * (1 - p) + 1e-6)[:, None]) + strength * np.eye(len(weights))
        weights -= np.linalg.solve(curve, X.T @ (p - y) + strength * weights)
    return weights


def predict(logged, liked, old, new, seed=0, redraws=REDRAWS):
    """logged: the group of each logged answer; liked: the reactions; old, new: for each question the groups of the fresh
    answers. Returns the predicted change of the share of liked answers, its 95% range, and "known": the share of the new
    version's answers that the old one gives too."""
    count, liked, rng = len(logged), np.asarray(liked, float), np.random.default_rng(seed)
    fold = rng.permutation(count) % FOLDS
    of_logged = np.array([features(o, n, g) for o, n, g in zip(old, new, logged)], float)
    of_all, question, in_new, in_old = [], [], [], []  # one line for each question and answer that a version gives
    for i in range(count):
        for group in dict.fromkeys(old[i] + new[i]):
            of_all.append(features(old[i], new[i], group))
            question.append(i)
            in_new.append(new[i].count(group) / len(new[i]))
            in_old.append(old[i].count(group) / len(old[i]))
    of_all, question = np.array(of_all, float), np.array(question)
    in_new, in_old = np.array(in_new), np.array(in_old)

    # Every reaction is guessed by a predictor that never saw this question.
    guess_logged, guess_all = np.zeros(count), np.zeros(len(question))
    for part in range(FOLDS):
        weights = ridge_logit(of_logged[fold != part], liked[fold != part])
        guess_logged[fold == part] = 1 / (1 + np.exp(-of_logged[fold == part] @ weights))
        here = fold[question] == part
        guess_all[here] = 1 / (1 + np.exp(-of_all[here] @ weights))
    guessed = np.bincount(question, (in_new - in_old) * guess_all, count)
    ratio = np.array([share(n, g, 0) / share(o, g) for o, n, g in zip(old, new, logged)])
    ratio = np.minimum(ratio, MOST_WEIGHT)

    def parts(rows):
        weight = ratio[rows] / max(ratio[rows].mean(), 1e-9)
        return guessed[rows].mean(), ((weight - 1) * (liked[rows] - guess_logged[rows])).mean()
    draws = np.array([parts(rng.integers(0, count, count)) for _ in range(redraws)])
    first, correction = parts(np.arange(count))
    noise = draws[:, 1].var()
    trust = max(0.0, 1 - 2 * noise / max(correction * correction, 1e-12))
    change = first + trust * correction
    known = float(np.mean([np.mean([answer in o + [g] for answer in n]) for o, n, g in zip(old, new, logged)]))
    # Answers the log never saw widen the range, less so when reactions of one kind are rare.
    rare = min(1, min(liked.mean(), 1 - liked.mean()) / .25)
    spread = np.sqrt((draws[:, 0] + trust * draws[:, 1]).var() + (1 - trust) ** 2 * noise
                     + (UNSEEN * rare * (1 - known)) ** 2)
    return dict(change=float(change), low=float(change - 1.96 * spread), high=float(change + 1.96 * spread), known=known)
