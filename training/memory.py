
import torch


MIB = 1024 ** 2


def estimate_training_memory(
    model_config,
    training_config,
):

    parameters = model_config.num_parameters

    tokens = (
        training_config.micro_batch_size
        * training_config.seq_len
    )

    chunk_tokens = min(
        tokens,
        training_config.loss_chunk_size,
    )

    return {
        "fp32_weights_mib": (
            parameters * 4 / MIB
        ),
        "fp32_gradients_mib": (
            parameters * 4 / MIB
        ),
        "adamw_states_mib": (
            parameters * 8 / MIB
        ),
        "persistent_training_mib": (
            parameters * 16 / MIB
        ),
        "full_fp32_logits_mib": (
            tokens
            * model_config.vocab_size
            * 4 / MIB
        ),
        "chunk_fp32_logits_mib": (
            chunk_tokens
            * model_config.vocab_size
            * 4 / MIB
        ),
    }


def reset_peak_memory(device):

    if device.type == "cuda":

        torch.cuda.reset_peak_memory_stats(
            device
        )


def get_memory_statistics(device):

    if device.type != "cuda":
        return {}

    return {
        "allocated_mib": (
            torch.cuda.memory_allocated(device)
            / MIB
        ),
        "reserved_mib": (
            torch.cuda.memory_reserved(device)
            / MIB
        ),
        "peak_allocated_mib": (
            torch.cuda.max_memory_allocated(device)
            / MIB
        ),
        "peak_reserved_mib": (
            torch.cuda.max_memory_reserved(device)
            / MIB
        ),
    }
