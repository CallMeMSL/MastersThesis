import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from pytorch_lightning import Callback
from pytorch_lightning.loggers import MLFlowLogger


class PlotGradientInMLFlowCallback(Callback):

    def __init__(self, graphs_per_epoch: int = 3, lower_bound=10e-10, upper_bound=0.02, scale="log"):
        super().__init__()
        self.graphs_per_epoch = graphs_per_epoch
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.scale = scale
        self.ave_max_grads = []
        self.layers = []
        self.steps = []

    def on_train_start(self, trainer, pl_module) -> None:
        plt.rcParams["figure.autolayout"] = True
        for n, p in pl_module.named_parameters():
            if p.requires_grad and ("bias" not in n):
                self.layers.append(n.removesuffix(".weight"))

    def on_after_backward(self, trainer, pl_module):
        check_every = trainer.num_training_batches // self.graphs_per_epoch
        if trainer.global_step % check_every == 0:
            ave_grads = []
            max_grads = []
            for n, p in pl_module.named_parameters():
                if p.requires_grad and ("bias" not in n):
                    grad = p.grad.abs().cpu()
                    ave_grads.append(grad.mean())
                    max_grads.append(grad.max())
            self.ave_max_grads.append((ave_grads, max_grads))
            self.steps.append(trainer.global_step)

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        fig, ax = plt.subplots(ncols=len(self.ave_max_grads), sharey=True,
                               figsize=(len(self.layers) // 5 * self.graphs_per_epoch, 15))
        fig.suptitle("Gradient flow")
        ax[0].set_ylabel("average gradient")
        ax[len(self.ave_max_grads) // 2].set_xlabel("Layers")
        for i, (ave_grads, max_grads) in enumerate(self.ave_max_grads):
            ax[i].bar(np.arange(len(max_grads)), ave_grads, alpha=0.6, lw=1, color="b")
            ax[i].bar(np.arange(len(max_grads)), max_grads, alpha=0.5, lw=1, color="c")
            oob_min = self.plot_out_of_min_bound_values(ave_grads)
            ax[i].bar(np.arange(len(oob_min)), oob_min, alpha=0.6, lw=1, color="r")
            ax[i].hlines(0, 0, len(ave_grads) + 1, lw=2, color="k")
            ax[i].set_xticks(range(0, len(ave_grads), 1))
            ax[i].set_xticklabels(self.layers, rotation="vertical")
            ax[i].set_xlim(left=0, right=len(ave_grads))
            ax[i].set_yscale(self.scale)
            ax[i].set_ylim(bottom=self.lower_bound, top=self.upper_bound)  # zoom in on the lower gradient regions
            ax[i].set_title(f"step {self.steps[i]}")
            ax[i].grid(True)
            ax[i].legend([Line2D([0], [0], color="c", lw=4),
                          Line2D([0], [0], color="b", lw=4),
                          Line2D([0], [0], color="k", lw=4),
                          Line2D([0], [0], color="r", lw=4)],
                         ['max-gradient', 'mean-gradient', 'zero-gradient', 'avg-oob-min-values'])
        fig.subplots_adjust(bottom=.1)
        # noinspection PyTypeChecker
        # just let it crash if we don't use MLFlowLogger
        client: MLFlowLogger = pl_module.logger
        client.experiment.log_figure(client.run_id, fig, f"gradient_flow_epoch_{trainer.current_epoch}.png")
        plt.close(fig)
        self.ave_max_grads.clear()
        self.steps.clear()

    def plot_out_of_min_bound_values(self, tensor: np.ndarray):
        return [self.lower_bound * 1.2 if 10e-20 < t < self.lower_bound else 0 for t in tensor]


class CheckBatchGradient(Callback):

    def on_train_start(self, trainer, model):
        n = 0

        example_input = model.example_input_array.to(model.device)
        example_input.requires_grad = True

        model.zero_grad()
        output = model(example_input)
        output[n].abs().sum().backward()

        zero_grad_inds = list(range(example_input.size(0)))
        zero_grad_inds.pop(n)

        if example_input.grad[zero_grad_inds].abs().sum().item() > 0:
            raise RuntimeError("Your model mixes data across the batch dimension!")
