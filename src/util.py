import torch
import torch.nn.functional as F
from torch import nn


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
