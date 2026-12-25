
import math

import torch

from torch import Tensor, nn


@torch.no_grad()
def tensor_statistics(tensor: Tensor) -> Tensor:
    """
    Return scalar statistics as a single device tensor.

    Order:
        RMS
        L2 norm
        Maximum absolute value
        Zero fraction
        Non-finite count
    """

    x = tensor.detach().float()

    l2_norm = torch.linalg.vector_norm(x)
    rms = l2_norm / math.sqrt(x.numel())

    max_abs = x.abs().amax()

    zero_fraction = (
        (x == 0).sum(dtype=torch.float32)
        / x.numel()
    )

    nonfinite_count = (
        (~torch.isfinite(x)).sum(dtype=torch.float32)
    )

    return torch.stack([
        rms,
        l2_norm,
        max_abs,
        zero_fraction,
        nonfinite_count,
    ])


def decode_statistics(values):
    return {
        "rms": values[0],
        "l2_norm": values[1],
        "max_abs": values[2],
        "zero_fraction": values[3],
        "nonfinite_count": int(values[4]),
    }


def collect_statistics_to_cpu(statistics):
    """
    Transfer all collected scalar statistics together,
    instead of synchronizing once per metric.
    """

    if not statistics:
        return {}

    names = list(statistics.keys())

    values = torch.stack([
        statistics[name]
        for name in names
    ]).cpu().tolist()

    return {
        name: decode_statistics(value)
        for name, value in zip(names, values)
    }


class TrainingDiagnostics:

    def __init__(self, model: nn.Module):
        self.model = model

        self.activation_enabled = False
        self.activation_stats = {}

        self.parameter_snapshots = {}
        self.hook_handles = []

        self._register_hooks()

    def _make_activation_hook(self, name):

        @torch.no_grad()
        def hook(module, inputs, output):

            if not self.activation_enabled:
                return

            # Record only the first execution.
            # Avoid duplicate checkpoint recomputations.
            if name in self.activation_stats:
                return

            if isinstance(output, Tensor):
                self.activation_stats[name] = (
                    tensor_statistics(output)
                )

        return hook

    def _register_hooks(self):

        monitored_modules = {
            "embedding": self.model.embedding,
            "final_norm": self.model.final_norm,
        }

        for index, block in enumerate(
            self.model.blocks
        ):
            prefix = f"blocks.{index}"

            monitored_modules[prefix] = block

            monitored_modules[
                f"{prefix}.attention"
            ] = block.attention

            monitored_modules[
                f"{prefix}.ffn"
            ] = block.ffn

        for name, module in monitored_modules.items():

            handle = module.register_forward_hook(
                self._make_activation_hook(name)
            )

            self.hook_handles.append(handle)

    def start_activation_collection(self):

        self.activation_stats.clear()
        self.activation_enabled = True

    def stop_activation_collection(self):

        self.activation_enabled = False

    def get_activation_statistics(self):

        return collect_statistics_to_cpu(
            self.activation_stats
        )

    @torch.no_grad()
    def get_gradient_statistics(self):

        statistics = {}

        for name, parameter in (
            self.model.named_parameters()
        ):
            if parameter.grad is None:
                continue

            statistics[name] = tensor_statistics(
                parameter.grad
            )

        return collect_statistics_to_cpu(
            statistics
        )

    @torch.no_grad()
    def get_parameter_statistics(self):

        statistics = {}

        for name, parameter in (
            self.model.named_parameters()
        ):
            if not parameter.requires_grad:
                continue

            statistics[name] = tensor_statistics(
                parameter
            )

        return collect_statistics_to_cpu(
            statistics
        )

    @torch.no_grad()
    def get_layer_gradient_statistics(self):
        """
        Aggregate gradient statistics per Transformer
        block, embedding and final normalization.
        """

        groups = {}

        for name, parameter in (
            self.model.named_parameters()
        ):
            if parameter.grad is None:
                continue

            if name.startswith("blocks."):
                parts = name.split(".")
                group = f"blocks.{parts[1]}"
            else:
                group = name.split(".")[0]

            grad = parameter.grad.detach().float()

            norm = torch.linalg.vector_norm(grad)

            if group not in groups:
                groups[group] = {
                    "squared_norms": [],
                    "max_values": [],
                    "zero_counts": [],
                    "nonfinite_counts": [],
                    "numel": 0,
                }

            entry = groups[group]

            entry["squared_norms"].append(
                norm.square()
            )

            entry["max_values"].append(
                grad.abs().amax()
            )

            entry["zero_counts"].append(
                (grad == 0).sum(dtype=torch.float32)
            )

            entry["nonfinite_counts"].append(
                (~torch.isfinite(grad)).sum(
                    dtype=torch.float32
                )
            )

            entry["numel"] += grad.numel()

        statistics = {}

        for name, entry in groups.items():

            squared_norm = torch.stack(
                entry["squared_norms"]
            ).sum()

            l2_norm = squared_norm.sqrt()

            rms = l2_norm / math.sqrt(
                entry["numel"]
            )

            max_abs = torch.stack(
                entry["max_values"]
            ).amax()

            zero_fraction = torch.stack(
                entry["zero_counts"]
            ).sum() / entry["numel"]

            nonfinite_count = torch.stack(
                entry["nonfinite_counts"]
            ).sum()

            statistics[name] = torch.stack([
                rms,
                l2_norm,
                max_abs,
                zero_fraction,
                nonfinite_count,
            ])

        return collect_statistics_to_cpu(
            statistics
        )

    @torch.no_grad()
    def snapshot_parameters(self):
        """
        Call immediately before an optimizer update.

        Optional: stores a full parameter copy.
        """

        self.parameter_snapshots = {
            name: parameter.detach().clone()
            for name, parameter
            in self.model.named_parameters()
            if parameter.requires_grad
        }

    @torch.no_grad()
    def get_update_statistics(self, eps=1e-12):
        """
        Call immediately after an optimizer update.

        Measures actual parameter changes, including
        optimizer momentum and weight decay.
        """

        if not self.parameter_snapshots:
            raise RuntimeError(
                "No parameter snapshot available"
            )

        names = []
        statistics = []

        for name, parameter in (
            self.model.named_parameters()
        ):
            if name not in self.parameter_snapshots:
                continue

            previous = (
                self.parameter_snapshots[name].float()
            )

            current = parameter.detach().float()

            update = current - previous

            weight_norm = torch.linalg.vector_norm(
                previous
            )

            update_norm = torch.linalg.vector_norm(
                update
            )

            update_ratio = (
                update_norm
                / weight_norm.clamp_min(eps)
            )

            names.append(name)

            statistics.append(torch.stack([
                weight_norm,
                update_norm,
                update_ratio,
            ]))

        values = torch.stack(
            statistics
        ).cpu().tolist()

        self.parameter_snapshots.clear()

        return {
            name: {
                "weight_norm": value[0],
                "update_norm": value[1],
                "update_ratio": value[2],
            }
            for name, value in zip(names, values)
        }

    def clear_snapshots(self):

        self.parameter_snapshots.clear()

    def close(self):

        self.activation_enabled = False

        for handle in self.hook_handles:
            handle.remove()

        self.hook_handles.clear()
        self.activation_stats.clear()
        self.parameter_snapshots.clear()

    def __enter__(self):
        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):
        self.close()
