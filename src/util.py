import hashlib

import fcntl
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from torch import nn


class SystemMutex:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        lock_id = hashlib.md5(self.name.encode('utf8')).hexdigest()
        self.fp = open(f'/tmp/.lock-{lock_id}.lck', 'wb')
        fcntl.flock(self.fp.fileno(), fcntl.LOCK_EX)

    def __exit__(self, _type, value, tb):
        fcntl.flock(self.fp.fileno(), fcntl.LOCK_UN)
        self.fp.close()


def far_frr(genuine, impostor, threshold):
    n_genuine = genuine.size(dim=0)
    n_impostor = impostor.size(dim=0)

    far = torch.sum(torch.lt(impostor, threshold)).cpu().numpy() / n_impostor
    frr = torch.sum(torch.ge(genuine, threshold)).cpu().numpy() / n_genuine

    return far, frr


def frange(start, stop, step):
    x = start
    while x < stop:
        yield x
        x += step


def approximate_eer(genuine_distances, impostor_distances):
    # search for min(abs(far-frr))
    # we do a simple linear search here, binary search would be more accurate
    best_dist = 1000000
    best_far_frr = (0, 0)

    start = torch.min(genuine_distances)
    stop = torch.max(impostor_distances)

    for threshold in frange(start, stop, (stop - start) / 10000):
        (far, frr) = far_frr(genuine_distances, impostor_distances, threshold)
        dist = abs(far - frr)

        if dist <= best_dist:
            best_far_frr = (far, frr)
            best_dist = dist
        else:
            break  # optimization: once distance starts to rise it doesn't get better anymore

    (far, frr) = best_far_frr
    return (far + frr) / 2  # approximation, pessimistic if dist is large


def plot_grad_flow(named_parameters):
    """Plots the gradients flowing through different layers in the net during training.
    Can be used for checking for possible gradient vanishing / exploding problems.

    Usage: Plug this function in Trainer class after loss.backwards() as
    "plot_grad_flow(self.model.named_parameters())" to visualize the gradient flow"""
    ave_grads = []
    max_grads = []
    layers = []
    for n, p in named_parameters:
        if p.requires_grad and ("bias" not in n):
            layers.append(n)
            grad = p.grad.abs()
            ave_grads.append(grad.mean())
            max_grads.append(grad.max())
    fig, ax = plt.subplots()
    max_grads = [x.cpu().numpy() for x in max_grads]
    ave_grads = [x.cpu().numpy() for x in ave_grads]
    ax.bar(np.arange(len(max_grads)), ave_grads, alpha=0.1, lw=1, color="b")
    ax.bar(np.arange(len(max_grads)), max_grads, alpha=0.1, lw=1, color="c")
    ax.hlines(0, 0, len(ave_grads) + 1, lw=2, color="k")
    ax.set_xticks(range(0, len(ave_grads), 1))
    ax.set_xticklabels(layers, rotation="vertical")
    ax.set_xlim(left=0, right=len(ave_grads))
    ax.set_ylim(bottom=-0.001, top=0.02)  # zoom in on the lower gradient regions
    ax.set_xlabel("Layers")
    ax.set_ylabel("average gradient")
    ax.set_title("Gradient flow")
    ax.grid(True)
    ax.legend([Line2D([0], [0], color="c", lw=4),
               Line2D([0], [0], color="b", lw=4),
               Line2D([0], [0], color="k", lw=4)], ['max-gradient', 'mean-gradient', 'zero-gradient'])

    return fig


class Normalize(nn.Module):
    r"""Applies the normalize function to an n-dimensional input Tensor
    so that each n_dim-element vector along dimension dim is normalized
    """
    __constants__ = ["dim"]
    dim: int | None

    def __init__(self, dim: int | None = None) -> None:
        super().__init__()
        self.dim = dim

    def __setstate__(self, state):
        super().__setstate__(state)
        if not hasattr(self, "dim"):
            self.dim = None

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return F.normalize(input, self.dim)

    def extra_repr(self) -> str:
        return "dim={dim}".format(dim=self.dim)
