from dataclasses import replace

from .config import ModelConfig


BASE_CONFIG = ModelConfig()


POSSIBLE_CONFIGS = {

    # Primary architecture
    "tessera_80m_base": BASE_CONFIG,

    # Shallower model with wider FFN
    "tessera_10L_2048FFN": replace(
            BASE_CONFIG,
            n_layers=10,
            d_ff=2048
        ),

    "tessera_8L_2304FFN": replace(
        BASE_CONFIG,
        n_layers=8,
        d_ff=2304
    ),

    "tessera_10L_1920FFN": replace(
        BASE_CONFIG,
        n_layers=10,
        d_ff=1920
    ),

    # Deeper architectures
    "tessera_12L_1536FFN": replace(
        BASE_CONFIG,
        n_layers=12,
        d_ff=1536
    ),

    "tessera_11L_1536FFN": replace(
        BASE_CONFIG,
        n_layers=11,
        d_ff=1536
    ),

    "tessera_12L_1408FFN": replace(
        BASE_CONFIG,
        n_layers=12,
        d_ff=1408
    ),

    "tessera_12L_1280FFN": replace(
        BASE_CONFIG,
        n_layers=12,
        d_ff=1280
    ),
}


def get_config(name: str) -> ModelConfig:

    if name not in POSSIBLE_CONFIGS:
        raise ValueError(
            f"Unknown configuration: {name}. "
            f"Available: {list(POSSIBLE_CONFIGS)}"
        )

    return POSSIBLE_CONFIGS[name]


def print_configs():

    header = (
        f"{'Model':<25}"
        f"{'Hidden':>8}"
        f"{'Layers':>8}"
        f"{'Q heads':>9}"
        f"{'KV heads':>10}"
        f"{'FFN':>8}"
        f"{'Parameters':>16}"
    )

    print(header)
    print("-" * len(header))

    for name, config in POSSIBLE_CONFIGS.items():

        print(
            f"{name:<25}"
            f"{config.d_model:>8}"
            f"{config.n_layers:>8}"
            f"{config.n_heads:>9}"
            f"{config.n_kv_heads:>10}"
            f"{config.d_ff:>8}"
            f"{config.num_parameters:>16,}"
        )


if __name__ == "__main__":
    print_configs()