
import math
import random
import time

import numpy as np
import torch

from model.transformer import TesseraLM

from training.device import (
    detect_device,
    select_gqa_mode,
)

from training.optimizer import create_optimizer
from training.scheduler import CosineLRScheduler

from training.diagnostics import TrainingDiagnostics
from training.checkpoint import CheckpointManager
from training.evaluate import evaluate
from training.metrics import MetricsLogger

from training.memory import (
    reset_peak_memory,
    get_memory_statistics,
)


def seed_everything(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Trainer:

    def __init__(
        self,
        config,
        train_loader,
        validation_loader=None,
        model=None,
        device_config=None,
    ):

        self.config = config

        self.train_loader = train_loader
        self.validation_loader = validation_loader

        seed_everything(config.seed)

        self.device_config = (
            device_config or detect_device()
        )

        self.device = self.device_config.device

        self.model = (
            model or TesseraLM(config.model_config)
        ).to(self.device)

        self.model.set_gqa_mode(
            select_gqa_mode(
                config.model_config,
                self.device_config,
                config.gqa_mode,
            )
        )

        self.model.set_activation_checkpointing(
            config.activation_checkpointing
        )

        self.optimizer = create_optimizer(
            self.model,
            config,
            self.device,
        )

        self.scheduler = CosineLRScheduler(
            self.optimizer,
            config,
        )

        self.scaler = (
            self.device_config.create_grad_scaler()
        )

        self.diagnostics = (
            TrainingDiagnostics(self.model)
            if config.diagnostics_enabled
            else None
        )

        self.forward_model = self.model

        if config.compile_model:

            self.forward_model = torch.compile(
                self.model
            )

        self.checkpoints = CheckpointManager(
            config.checkpoint_dir,
            config.keep_last_checkpoints,
        )

        self.logger = MetricsLogger(
            config.log_dir
        )

        self.progress = {
            "global_step": 0,
            "tokens_seen": 0,
            "skipped_steps": 0,
            "clipped_steps": 0,
            "attempted_steps": 0,
        }

        self.consecutive_skips = 0

    def resume(self, path=None):

        path = path or self.checkpoints.latest()

        if path is None:
            raise FileNotFoundError(
                "No checkpoint available"
            )

        self.progress = self.checkpoints.load(
            path,
            self.model,
            self.optimizer,
            self.scaler,
            self.train_loader,
            self.config,
        )

    def save(self):

        return self.checkpoints.save(
            self.model,
            self.optimizer,
            self.scaler,
            self.config,
            self.train_loader,
            self.progress,
        )

    def train_step(self):

        config = self.config

        step = self.progress["global_step"]

        accumulation = (
            config.gradient_accumulation_steps
        )

        required_sequences = (
            accumulation
            * self.train_loader.batch_size
        )

        if (
            self.train_loader.cursor
            + required_sequences
            > len(self.train_loader.dataset)
        ):
            raise StopIteration(
                "Insufficient corpus tokens"
            )

        collect = (
            self.diagnostics is not None
            and step % config.diagnostics_interval == 0
        )

        self.model.train()

        self.optimizer.zero_grad(
            set_to_none=True
        )

        lr = self.scheduler.step(step)

        reset_peak_memory(self.device)

        if self.device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()

        total_loss = torch.zeros(
            (),
            device=self.device,
        )

        for micro_step in range(accumulation):

            inputs, targets = (
                self.train_loader.next_batch()
            )

            inputs = inputs.to(
                self.device,
                non_blocking=True,
            )

            targets = targets.to(
                self.device,
                non_blocking=True,
            )

            monitor_activation = (
                collect
                and config.monitor_activations
                and micro_step == 0
            )

            if monitor_activation:

                self.diagnostics.start_activation_collection()

            with self.device_config.autocast_context():

                _, loss = self.forward_model(
                    inputs,
                    targets=targets,
                    return_logits=(
                        not config.memory_efficient_loss
                    ),
                    loss_chunk_size=config.loss_chunk_size,
                )

                scaled_loss = loss / accumulation

            if monitor_activation:

                self.diagnostics.stop_activation_collection()

            self.scaler.scale(
                scaled_loss
            ).backward()

            total_loss += loss.detach()

        self.scaler.unscale_(self.optimizer)

        diagnostics_record = {}

        if collect:

            if config.monitor_activations:

                diagnostics_record["activations"] = (
                    self.diagnostics.get_activation_statistics()
                )

            if config.monitor_gradients:

                diagnostics_record["gradients"] = (
                    self.diagnostics.get_gradient_statistics()
                )

                diagnostics_record["layer_gradients"] = (
                    self.diagnostics.get_layer_gradient_statistics()
                )

            if config.monitor_parameter_stats:

                diagnostics_record["parameters"] = (
                    self.diagnostics.get_parameter_statistics()
                )

        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            config.max_grad_norm,
        )

        mean_loss = (
            total_loss / accumulation
        ).item()

        grad_norm_value = grad_norm.item()

        finite = (
            math.isfinite(mean_loss)
            and math.isfinite(grad_norm_value)
        )

        self.progress["attempted_steps"] += 1

        snapshot = (
            collect
            and config.monitor_parameter_updates
            and finite
        )

        if snapshot:
            self.diagnostics.snapshot_parameters()

        updated = False

        if finite:

            previous_scale = self.scaler.get_scale()

            self.scaler.step(self.optimizer)
            self.scaler.update()

            updated = (
                not self.scaler.is_enabled()
                or self.scaler.get_scale() >= previous_scale
            )

        elif self.scaler.is_enabled():

            # Do not apply an invalid update.
            self.scaler.update(
                new_scale=max(
                    self.scaler.get_scale() / 2,
                    1.0,
                )
            )

        if snapshot:

            diagnostics_record["updates"] = (
                self.diagnostics.get_update_statistics()
            )

        self.progress["tokens_seen"] += (
            config.tokens_per_step
        )

        if updated:

            self.progress["global_step"] += 1

            self.consecutive_skips = 0

            if grad_norm_value > config.max_grad_norm:

                self.progress["clipped_steps"] += 1

        else:

            self.progress["skipped_steps"] += 1

            self.consecutive_skips += 1

        self.optimizer.zero_grad(
            set_to_none=True
        )

        if self.device.type == "cuda":
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        metrics = {
            "event": "training",
            "step": self.progress["global_step"],
            "tokens_seen": self.progress["tokens_seen"],
            "loss": mean_loss,
            "learning_rate": lr,
            "grad_norm": grad_norm_value,
            "updated": updated,
            "step_seconds": elapsed,
            "tokens_per_second": (
                config.tokens_per_step
                / max(elapsed, 1e-9)
            ),
            "skipped_steps": (
                self.progress["skipped_steps"]
            ),
            "clipped_steps": (
                self.progress["clipped_steps"]
            ),
            **get_memory_statistics(self.device),
        }

        self.logger.log(metrics)

        if diagnostics_record:

            self.logger.log({
                "event": "diagnostics",
                "step": metrics["step"],
                **diagnostics_record,
            })

        if (
            self.consecutive_skips
            >= config.max_consecutive_skipped_steps
        ):
            raise FloatingPointError(
                "Too many consecutive invalid updates"
            )

        return metrics

    def fit(self, max_steps=None):

        target = self.config.total_steps

        if max_steps is not None:

            target = min(
                target,
                self.progress["global_step"] + max_steps,
            )

        try:

            while (
                self.progress["global_step"] < target
                and self.progress["tokens_seen"]
                + self.config.tokens_per_step
                <= self.config.scheduled_tokens
            ):

                try:

                    metrics = self.train_step()

                except StopIteration:

                    print("Training corpus exhausted")
                    break

                step = self.progress["global_step"]

                if (
                    step % self.config.log_interval == 0
                    or not metrics["updated"]
                ):

                    self.logger.print_training(metrics)

                if not metrics["updated"]:
                    continue

                if (
                    self.validation_loader is not None
                    and step % self.config.eval_interval == 0
                ):

                    result = evaluate(
                        self.model,
                        self.validation_loader,
                        self.config,
                        self.device_config,
                    )

                    self.logger.log({
                        "event": "validation",
                        "step": step,
                        **result,
                    })

                    print(result)

                if (
                    step
                    % self.config.checkpoint_interval
                    == 0
                ):

                    self.save()

            self.save()

            return dict(self.progress)

        finally:

            if self.diagnostics is not None:
                self.diagnostics.close()
