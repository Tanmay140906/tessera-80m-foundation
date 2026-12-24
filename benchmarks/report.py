import json
import argparse

from pathlib import Path


OPERATIONS = (
    "inference_forward",
    "training_forward",
    "forward_backward",
    "training_update"
)


def generate_report(data):

    hardware = data["hardware"]

    lines = [
        "# Tessera-LM V0 vs V1 Benchmark Report",
        "",
        "## Hardware and Environment",
        ""
    ]

    for key, value in hardware.items():

        lines.append(
            f"- **{key}:** {value}"
        )

    lines.extend([
        "",
        "## Benchmark Configuration",
        "",
        f"- Warmup iterations: "
        f"{data['config']['warmup_iterations']}",

        f"- Measured iterations: "
        f"{data['config']['benchmark_iterations']}",

        f"- Seed: {data['config']['seed']}",

        "- Precision: FP32",
        "- Activation checkpointing: Disabled",
        "- Compilation: Disabled",
        "- Dataset: Synthetic token IDs",
        "",
        "## Performance Results",
        ""
    ])

    for workload in data["workloads"]:

        batch = workload["batch_size"]
        seq = workload["sequence_length"]

        reference = workload["v0"]
        optimized = workload["v1"]

        lines.extend([
            f"### Batch {batch}, Sequence {seq}",
            "",
            f"Parameters: {reference['parameters']:,}",
            "",
            "| Operation | V0 ms | V1 ms | Speedup |",
            "|---|---:|---:|---:|"
        ])

        for operation in OPERATIONS:

            ref_ms = reference[operation]["median_ms"]
            opt_ms = optimized[operation]["median_ms"]

            speedup = ref_ms / opt_ms

            lines.append(
                f"| {operation} | "
                f"{ref_ms:.3f} | "
                f"{opt_ms:.3f} | "
                f"{speedup:.3f}x |"
            )

        lines.extend([
            "",
            "| Operation | V0 tokens/s | V1 tokens/s |",
            "|---|---:|---:|"
        ])

        for operation in OPERATIONS:

            ref_tps = reference[operation][
                "tokens_per_second"
            ]

            opt_tps = optimized[operation][
                "tokens_per_second"
            ]

            lines.append(
                f"| {operation} | "
                f"{ref_tps:,.2f} | "
                f"{opt_tps:,.2f} |"
            )

        lines.extend([
            "",
            "#### Numerical Comparison",
            "",
            "| Metric | V0 | V1 |",
            "|---|---:|---:|",

            f"| Initial loss | "
            f"{reference['initial_loss']:.8f} | "
            f"{optimized['initial_loss']:.8f} |",

            f"| Final loss | "
            f"{reference['final_loss']:.8f} | "
            f"{optimized['final_loss']:.8f} |",

            ""
        ])

        if reference["training_update"][
            "peak_allocated_mib"
        ] is not None:

            lines.extend([
                "#### GPU Memory",
                "",
                "| Operation | V0 MiB | V1 MiB | Reduction |",
                "|---|---:|---:|---:|"
            ])

            for operation in OPERATIONS:

                ref_memory = reference[operation][
                    "peak_allocated_mib"
                ]

                opt_memory = optimized[operation][
                    "peak_allocated_mib"
                ]

                reduction = (
                    1 - opt_memory / ref_memory
                ) * 100

                lines.append(
                    f"| {operation} | "
                    f"{ref_memory:.2f} | "
                    f"{opt_memory:.2f} | "
                    f"{reduction:.2f}% |"
                )

            lines.append("")

    lines.extend([
        "## Limitations",
        "",
        "- Synthetic data measures computational performance, "
        "not language modeling quality.",

        "- CPU peak memory is not measured.",

        "- Training updates repeatedly use the same batch.",

        "- GPU results must be measured separately from CPU results.",

        "- Validation loss and perplexity require real corpus experiments."
    ])

    return "\n".join(lines)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "input",
        type=Path
    )

    args = parser.parse_args()

    with args.input.open(
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    report = generate_report(data)

    output = args.input.with_suffix(".md")

    output.write_text(
        report,
        encoding="utf-8"
    )

    print(f"Report saved to: {output}")


if __name__ == "__main__":
    main()