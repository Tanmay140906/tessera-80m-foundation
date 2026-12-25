
import math

import torch


@torch.inference_mode()
def evaluate(
    model,
    loader,
    config,
    device_config,
):

    was_training = model.training

    previous_cursor = loader.cursor

    model.eval()
    loader.reset()

    device = device_config.device

    loss_sum = torch.zeros(
        (),
        device=device,
        dtype=torch.float64,
    )

    token_count = 0
    batches = 0

    try:

        for _ in range(config.eval_batches):

            try:
                inputs, targets = loader.next_batch()
            except StopIteration:
                break

            inputs = inputs.to(
                device,
                non_blocking=True,
            )

            targets = targets.to(
                device,
                non_blocking=True,
            )

            with device_config.autocast_context():

                _, loss = model(
                    inputs,
                    targets=targets,
                    return_logits=(
                        not config.memory_efficient_loss
                    ),
                    loss_chunk_size=config.loss_chunk_size,
                )

            count = targets.numel()

            loss_sum += loss.double() * count

            token_count += count
            batches += 1

        if token_count == 0:
            raise RuntimeError(
                "Validation dataset is empty"
            )

        mean_loss = (
            loss_sum / token_count
        ).item()

        perplexity = (
            math.exp(mean_loss)
            if mean_loss < 709
            else float("inf")
        )

        return {
            "validation_loss": mean_loss,
            "perplexity": perplexity,
            "validation_tokens": token_count,
            "validation_batches": batches,
        }

    finally:

        loader.cursor = previous_cursor

        model.train(was_training)
