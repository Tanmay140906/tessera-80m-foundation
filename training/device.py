
from contextlib import nullcontext
from dataclasses import dataclass

import torch

from model.attention_backend import (
    scaled_dot_product_attention,
)


@dataclass(frozen=True)
class DeviceConfig:

    device: torch.device
    dtype: torch.dtype

    use_amp: bool
    use_grad_scaler: bool

    def autocast_context(self):

        if not self.use_amp:
            return nullcontext()

        return torch.autocast(
            device_type=self.device.type,
            dtype=self.dtype,
        )

    def create_grad_scaler(self):

        return torch.amp.GradScaler(
            "cuda",
            enabled=self.use_grad_scaler,
        )


def detect_device():

    if not torch.cuda.is_available():

        return DeviceConfig(
            device=torch.device("cpu"),
            dtype=torch.float32,
            use_amp=False,
            use_grad_scaler=False,
        )

    bf16_supported = torch.cuda.is_bf16_supported(
        including_emulation=False
    )

    return DeviceConfig(
        device=torch.device("cuda"),
        dtype=(
            torch.bfloat16
            if bf16_supported
            else torch.float16
        ),
        use_amp=True,
        use_grad_scaler=not bf16_supported,
    )


def select_gqa_mode(
    model_config,
    device_config,
    requested_mode="auto",
):

    modes = (
        ("native", "expanded")
        if requested_mode == "auto"
        else (requested_mode,)
    )

    errors = []

    for mode in modes:

        try:

            q = torch.randn(
                1,
                model_config.n_heads,
                32,
                model_config.head_dim,
                device=device_config.device,
                dtype=device_config.dtype,
                requires_grad=True,
            )

            k = torch.randn(
                1,
                model_config.n_kv_heads,
                32,
                model_config.head_dim,
                device=device_config.device,
                dtype=device_config.dtype,
                requires_grad=True,
            )

            v = torch.randn_like(
                k,
                requires_grad=True,
            )

            output = scaled_dot_product_attention(
                q,
                k,
                v,
                is_causal=True,
                gqa_mode=mode,
            )

            output.float().square().mean().backward()

            if device_config.device.type == "cuda":
                torch.cuda.synchronize()

            if not torch.isfinite(output).all():
                raise RuntimeError(
                    "Non-finite attention output"
                )

            print(f"Selected GQA mode: {mode}")

            return mode

        except (RuntimeError, NotImplementedError) as exc:

            errors.append(f"{mode}: {exc}")

    raise RuntimeError(
        "No compatible GQA backend:\n"
        + "\n".join(errors)
    )


def print_device_info(config):

    print(f"PyTorch: {torch.__version__}")
    print(f"Device: {config.device}")
    print(f"Precision: {config.dtype}")
    print(f"AMP: {config.use_amp}")
    print(f"GradScaler: {config.use_grad_scaler}")

    if config.device.type == "cuda":

        properties = torch.cuda.get_device_properties(
            config.device
        )

        print(f"GPU: {properties.name}")

        print(
            "VRAM: "
            f"{properties.total_memory / 1024**3:.2f} GiB"
        )


if __name__ == "__main__":
    print_device_info(detect_device())
