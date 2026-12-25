"""Recovery entry point; original training modules remain unchanged."""
import argparse
import hashlib
import os
import shutil
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from model.config import ModelConfig
from training.config import TrainingConfig
from training.dataset import BinaryTokenDataset, SequentialBatchLoader
from training.evaluate import evaluate
from training.trainer import Trainer

SEED = 42
REPLAY = 0.05
VAL_BATCHES = 128


class IndexedLoader(SequentialBatchLoader):
    def __init__(self, dataset, batch_size, indices, pin_memory=False):
        super().__init__(dataset, batch_size, pin_memory)
        self.indices = np.asarray(indices, dtype='<u4')
        if self.indices.ndim != 1 or len(self.indices) % batch_size:
            raise ValueError('Invalid index array')
        if len(self.indices) and self.indices.max() >= len(dataset):
            raise ValueError('Index outside corpus')
        self.digest = hashlib.sha256(self.indices.tobytes()).hexdigest()

    def __len__(self):
        return len(self.indices) // self.batch_size

    def next_batch(self):
        end = self.cursor + self.batch_size
        if end > len(self.indices):
            raise StopIteration('Index pool exhausted')
        pairs = [self.dataset[int(i)] for i in self.indices[self.cursor:end]]
        x, y = (torch.stack(items) for items in zip(*pairs))
        if self.pin_memory:
            x, y = x.pin_memory(), y.pin_memory()
        self.cursor = end
        return x, y

    def state_dict(self):
        return {**super().state_dict(), 'index_digest': self.digest, 'validation_identity': getattr(self, 'validation_identity', None)}

    def load_state_dict(self, state):
        if state.get('index_digest') != self.digest:
            raise ValueError('Recovery permutation mismatch')
        if state.get('validation_identity') != getattr(self, 'validation_identity', None):
            raise ValueError('Validation identity mismatch')
        super().load_state_dict(state)
        if self.cursor > len(self.indices) or self.cursor % self.batch_size:
            raise ValueError('Invalid recovery cursor')


def make_plan(dataset, consumed, remaining, seed=SEED):
    if not 0 <= consumed <= len(dataset) or remaining < 0:
        raise ValueError('Invalid legacy cursor or budget')
    replay = round(remaining * REPLAY)
    unseen = remaining - replay
    if replay > consumed or unseen > len(dataset) - consumed:
        raise ValueError('Insufficient distinct sequences for requested mix')
    rng = np.random.Generator(np.random.PCG64(seed))
    old = rng.choice(consumed, replay, replace=False)
    new = rng.choice(len(dataset) - consumed, unseen, replace=False) + consumed
    indices = np.concatenate((old, new)).astype('<u4')
    rng.shuffle(indices)
    return indices


def validation_plan(dataset, count):
    if count > len(dataset):
        raise ValueError('Insufficient validation sequences')
    # One random sequence from each equal-sized stratum of the global stream.
    rng = np.random.Generator(np.random.PCG64(SEED + 1))
    edges = np.arange(count + 1, dtype=np.int64) * len(dataset) // count
    return rng.integers(edges[:-1], edges[1:]).astype('<u4')


class RecoveryTrainer(Trainer):
    def __init__(self, *args, legacy_validation, persistent_logs, **kwargs):
        super().__init__(*args, **kwargs)
        self.legacy_validation = legacy_validation
        self.persistent_logs = Path(persistent_logs)

    def evaluate_both(self):
        for name, loader, cfg in (
            ('representative', self.validation_loader, replace(self.config, eval_batches=VAL_BATCHES)),
            ('legacy_prefix', self.legacy_validation, replace(self.config, eval_batches=32)),
        ):
            result = evaluate(self.model, loader, cfg, self.device_config)
            record = {'event': 'validation', 'protocol': name,
                      'step': self.progress['global_step'], **result}
            self.logger.log(record)
            print(record, flush=True)

    def sync_logs(self):
        self.persistent_logs.mkdir(parents=True, exist_ok=True)
        dest = self.persistent_logs / (self.logger.directory.name + ".jsonl")
        tmp = dest.with_suffix('.tmp')
        shutil.copyfile(self.logger.path, tmp)
        os.replace(tmp, dest)

    def save(self):
        path = super().save()
        self.sync_logs()
        return path

    def fit(self, max_steps=None):
        target = self.config.total_steps
        if max_steps is not None:
            target = min(target, self.progress['global_step'] + max_steps)
        try:
            while self.progress['global_step'] < target:
                needed = self.config.gradient_accumulation_steps * self.train_loader.batch_size
                if self.train_loader.cursor + needed > len(self.train_loader.indices):
                    print('Scheduled token budget exhausted; skipped updates may reduce final step.')
                    break
                metrics = self.train_step()
                step = self.progress['global_step']
                if step % self.config.log_interval == 0 or not metrics['updated']:
                    self.logger.print_training(metrics)
                if not metrics['updated']:
                    continue
                if step % self.config.eval_interval == 0:
                    self.evaluate_both()
                if step % self.config.checkpoint_interval == 0:
                    self.save()
            self.save()
            return dict(self.progress)
        finally:
            if self.diagnostics is not None:
                self.diagnostics.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--anchor', required=True, type=Path)
    p.add_argument('--train-files', nargs='+', required=True)
    p.add_argument('--val-files', nargs='+', required=True)
    p.add_argument('--run-dir', required=True, type=Path)
    p.add_argument('--local-log-dir', required=True, type=Path)
    p.add_argument('--max-steps', type=int, default=250)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    if a.max_steps <= 0:
        p.error('--max-steps must be positive')
    anchor = torch.load(a.anchor, map_location='cpu', weights_only=False)
    old = anchor['config'].copy()
    old['model_config'] = ModelConfig(**old['model_config'])
    original = TrainingConfig(**old)
    if original.total_steps != 24670 or original.seed != SEED:
        raise ValueError('Unexpected original schedule or seed')
    train = BinaryTokenDataset(sorted(a.train_files), original.seq_len, original.model_config.vocab_size)
    val = BinaryTokenDataset(sorted(a.val_files), original.seq_len, original.model_config.vocab_size)
    legacy = SequentialBatchLoader(train, original.micro_batch_size)
    legacy.load_state_dict(anchor['loader'])
    consumed = legacy.cursor
    progress = anchor['progress']
    if consumed * original.seq_len != progress['tokens_seen']:
        raise ValueError('Legacy token accounting mismatch')
    remaining = (original.scheduled_tokens - progress['tokens_seen']) // original.seq_len
    indices = make_plan(train, consumed, remaining)
    print(f'Anchor step={progress["global_step"]}, consumed={consumed}, remaining={remaining}, replay={int((indices < consumed).sum())}')
    del anchor
    ckpt_dir = a.run_dir / 'checkpoints'
    if a.anchor.resolve().parent == ckpt_dir.resolve():
        raise ValueError('Anchor must be outside rotating recovery directory')
    session = a.local_log_dir / f"session_{time.time_ns()}"
    cfg = replace(original, checkpoint_dir=str(ckpt_dir), log_dir=str(session), keep_last_checkpoints=2)
    loader = IndexedLoader(train, cfg.micro_batch_size, indices, cfg.pin_memory)
    validation = IndexedLoader(val, cfg.micro_batch_size, validation_plan(val, VAL_BATCHES * cfg.micro_batch_size), cfg.pin_memory)
    loader.validation_identity = (val.fingerprint, validation.digest)
    prefix = SequentialBatchLoader(val, cfg.micro_batch_size, cfg.pin_memory)
    persistent = a.run_dir / 'logs'
    trainer = RecoveryTrainer(cfg, loader, validation, legacy_validation=prefix, persistent_logs=persistent)
    if a.resume:
        if trainer.checkpoints.latest() is None:
            raise FileNotFoundError('No recovery checkpoint')
        trainer.resume()
    else:
        if trainer.checkpoints.latest() is not None:
            raise ValueError('Recovery run already exists; use --resume or a fresh directory')
        # Restore original state with the original loader, then switch to the new pool.
        trainer.train_loader = legacy
        trainer.resume(a.anchor)
        trainer.train_loader = loader
    # Keep original config for checkpoint compatibility; only evaluation uses 128 batches.
    trainer.evaluate_both()
    if not a.resume:
        trainer.save()
    print(trainer.fit(a.max_steps))


if __name__ == '__main__':
    main()
