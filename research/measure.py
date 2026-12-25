"""Error rates, and how sure we can be of them."""

import numpy as np


def rates(real: np.ndarray, fake: np.ndarray, w_real=None, w_fake=None):
    """Share of real voices refused and of fakes let pass, for a threshold just above each score."""
    scores = np.concatenate([real, fake])
    order = np.argsort(scores, kind="stable")
    w_real = np.ones(len(real)) if w_real is None else w_real
    w_fake = np.ones(len(fake)) if w_fake is None else w_fake
    a = np.concatenate([w_real, np.zeros(len(fake))])[order]
    b = np.concatenate([np.zeros(len(real)), w_fake])[order]
    refused = np.concatenate([[0], np.cumsum(a)]) / a.sum()
    passed = 1 - np.concatenate([[0], np.cumsum(b)]) / b.sum()
    last = np.concatenate([[True], np.diff(scores[order]) > 0, [True]])  # equal scores move together
    return refused[last], passed[last], np.concatenate([[-np.inf], scores[order]])[last]


def eer(real, fake, w_real=None, w_fake=None) -> float:
    """Equal error rate: the error when both kinds of mistake are as frequent. 0.5 is chance."""
    refused, passed, _ = rates(np.asarray(real), np.asarray(fake), w_real, w_fake)
    i = int(np.argmax(refused >= passed))
    if i == 0:
        return float(refused[0] + passed[0]) / 2
    before, after = passed[i - 1] - refused[i - 1], refused[i] - passed[i]
    part = before / max(before + after, 1e-12)
    return float(refused[i - 1] + part * (refused[i] - refused[i - 1]))


def threshold(real, fake, w_real=None, w_fake=None) -> float:
    """Score where both kinds of mistake are as frequent."""
    refused, passed, place = rates(np.asarray(real), np.asarray(fake), w_real, w_fake)
    i = int(np.argmin(np.abs(refused - passed)))
    scores = np.sort(np.concatenate([real, fake]))
    above = scores[scores > place[i]]
    return float((place[i] + above[0]) / 2) if len(above) and np.isfinite(place[i]) else float(scores[0])


def quantile(scores, share: float, w=None) -> float:
    """Score below which there is this share of the windows, or of their weight."""
    if w is None:
        return float(np.quantile(scores, share))
    order = np.argsort(scores)
    total = np.cumsum(w[order])
    return float(scores[order][np.searchsorted(total, share * total[-1])])


def mean_eer(scores, real, fake, w=None) -> float:
    """Average over conditions. `scores` is (conditions, windows), `real` and `fake` are masks."""
    a, b = (None, None) if w is None else (w[real], w[fake])
    return float(np.mean([eer(row[real], row[fake], a, b) for row in scores]))


def one_threshold(scores, real, fake) -> float:
    """The same error when one threshold must serve in all conditions, as in the application."""
    return eer(scores[:, real].ravel(), scores[:, fake].ravel())


def interval(scores, real, fake, voice, draws: int = 400, seed: int = 0, other=None) -> tuple[float, float]:
    """95 % interval of `mean_eer` when whole voices are drawn again with replacement.

    With `other`, the scores of a second detector: interval of the difference, same voices for both.
    """
    rng = np.random.default_rng(seed)
    voice = np.asarray(voice)
    found = []
    for _ in range(draws):
        w = np.zeros(len(voice))
        for mask in (real, fake):
            names = np.unique(voice[mask])
            for name, times in zip(*np.unique(rng.choice(names, len(names)), return_counts=True)):
                w[mask & (voice == name)] = times
        found.append(mean_eer(scores, real, fake, w) - (0 if other is None else mean_eer(other, real, fake, w)))
    return float(np.percentile(found, 2.5)), float(np.percentile(found, 97.5))
