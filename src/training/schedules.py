from __future__ import annotations
import math

class WarmupCosineScheduler:

    def __init__(self, optimizer, total_steps, warmup_steps, max_lr, min_lr):
        if total_steps < 1:
            raise ValueError('total_steps must be positive')
        self.optimizer = optimizer
        self.total_steps = int(total_steps)
        self.warmup_steps = max(0, int(warmup_steps))
        self.max_lr = float(max_lr)
        self.min_lr = float(min_lr)
        self.step_number = 0
        self._set_lr(self.min_lr if self.warmup_steps else self.max_lr)

    def _learning_rate(self):
        if self.warmup_steps and self.step_number < self.warmup_steps:
            fraction = (self.step_number + 1) / self.warmup_steps
            return self.min_lr + fraction * (self.max_lr - self.min_lr)
        decay_steps = max(1, self.total_steps - self.warmup_steps)
        progress = min(1.0, (self.step_number - self.warmup_steps) / decay_steps)
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return self.min_lr + cosine * (self.max_lr - self.min_lr)

    def _set_lr(self, learning_rate):
        for group in self.optimizer.param_groups:
            group['lr'] = learning_rate

    def step(self):
        self._set_lr(self._learning_rate())
        self.step_number += 1

    def get_last_lr(self):
        return [group['lr'] for group in self.optimizer.param_groups]

    def state_dict(self):
        return {'step_number': self.step_number}

    def load_state_dict(self, state):
        self.step_number = int(state['step_number'])
        self._set_lr(self._learning_rate())
