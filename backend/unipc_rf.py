"""Second-order UniPC BH2 on the paired MAGI-2 rectified-flow schedule."""
import math

import torch

NAME = "unipc2_bh2_logsnr"


def schedule(steps, shift):
    """Include pure noise and clean endpoints outside the finite Euler-16 window."""
    if steps < 3:
        t = torch.linspace(1., 0., steps + 1, dtype=torch.float64)
    else:
        bound = math.log(15)
        u = torch.sigmoid(torch.linspace(bound, -bound, steps - 1, dtype=torch.float64))
        t = torch.cat((u.new_ones(1), u, u.new_zeros(1)))
    return (shift * t / (1 + (shift - 1) * t)).float()


class UniPC2:
    """One history per clip and modality. Each call consumes one velocity evaluation."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.state = {}

    def advance(self, x, velocity, sigma, target):
        s, t = float(sigma), float(target)
        clean = x - s * velocity.float()
        if t == 0:
            self.reset()
            return clean

        old = self.state
        if old:
            # Correct the previous predictor with the newly available clean estimate.
            x = old["base"] + old["weight"] * (
                old["history"] + old["correct"] * (clean - old["clean"])
            )
        ratio = t / s
        weight = 1 - ratio
        base = ratio * x + weight * clean
        if s == 1:
            # At pure noise log-SNR is -infinity. Start with a first-order step.
            self.reset()
            return base

        h = math.log((1 - t) * s / (t * (1 - s)))
        result, history, correct = base, 0., .5
        if old:
            r = -old["h"] / h
            b = math.expm1(-h)
            b1 = (b / (-h) - 1) / b
            b2 = (2 * (b / (-h) - 1) / (-h) - 1) / b
            a = (b2 - b1) / (r - 1)
            slope = (old["clean"] - clean) / r
            result = base + .5 * weight * slope
            history, correct = a * slope, b1 - a
        self.state = dict(base=base, weight=weight, history=history, correct=correct, clean=clean, h=h)
        return result
