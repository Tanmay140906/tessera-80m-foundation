from dataclasses import dataclass
from contextlib import nullcontext

import torch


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
            dtype=self.dtype
        )

    def create_grad_scaler(self):

        return torch.amp.GradScaler(
            "cuda",
            enabled=self.use_grad_scaler
        )


def detect_device() -> DeviceConfig:

    if not torch.cuda.is_available():

        return DeviceConfig(
            device=torch.device("cpu"),
            dtype=torch.float32,
            use_amp=False,
            use_grad_scaler=False
        )

    device = torch.device("cuda")

    if torch.cuda.is_bf16_supported(
        including_emulation=False
    ):
        dtype = torch.bfloat16

    else:
        dtype = torch.float16

    return DeviceConfig(
        device=device,
        dtype=dtype,
        use_amp=True,
        use_grad_scaler=(dtype == torch.float16)
    )


def print_device_info(config: DeviceConfig):

    print(f"PyTorch: {torch.__version__}")
    print(f"Device: {config.device}")
    print(f"Precision: {config.dtype}")
    print(f"AMP: {config.use_amp}")
    print(f"GradScaler: {config.use_grad_scaler}")

    if config.device.type == "cuda":

        props = torch.cuda.get_device_properties(
            config.device
        )

        print(f"GPU: {props.name}")
        print(f"CUDA: {torch.version.cuda}")

        print(
            f"VRAM: "
            f"{props.total_memory / 1024**3:.2f} GiB"
        )

        print(
            f"Compute capability: "
            f"{props.major}.{props.minor}"
        )


if __name__ == "__main__":

    config = detect_device()
    print_device_info(config)