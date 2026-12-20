"""
Online Self-Supervised Adaptation via LDPC Syndrome Verification.

Implements Algorithm 1:
  - Disagreement threshold epsilon_thresh (default 0.12) admits only
    high-confidence syndrome-verified pseudo-labels.
  - Supports both Experience Replay (use_replay=True, proposed) and
    no-replay online updates (use_replay=False, ablation baseline).
  - Logs per-slot acceptance history, gradient updates, and empirical
    pseudo-label accuracy for transition and threshold analyses.
"""

import collections
import random
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim


class ExperienceReplayBuffer:
    """
    Fixed-capacity circular buffer of (y_grid, pseudo_label_bits) pairs.

    Quality gates:
      1. LDPC decoder reports zero syndrome (valid codeword).
      2. Hamming disagreement between raw hard decisions and decoded bits
         does not exceed `epsilon_thresh`.
    """

    def __init__(self, capacity: int = 2048, epsilon_thresh: float = 0.12):
        self.capacity = capacity
        self.epsilon_thresh = epsilon_thresh
        self._buffer: collections.deque = collections.deque(maxlen=capacity)
        self.total_offered = 0
        self.total_admitted = 0

    def try_admit(
        self,
        y_grid: torch.Tensor,
        raw_hard_bits: torch.Tensor,
        decoded_bits: torch.Tensor,
        syndrome_zero: bool,
    ) -> tuple:
        """
        Attempt to admit one sample.

        Returns
        -------
        (admitted: bool, disagreement: float)
        """
        self.total_offered += 1
        disagreement = (raw_hard_bits != decoded_bits).float().mean().item()

        if not syndrome_zero:
            return False, disagreement

        if disagreement > self.epsilon_thresh:
            return False, disagreement

        self._buffer.append((
            y_grid.detach().cpu(),
            decoded_bits.detach().cpu(),
        ))
        self.total_admitted += 1
        return True, disagreement

    def sample(self, batch_size: int):
        if len(self._buffer) < batch_size:
            return None, None
        samples = random.sample(list(self._buffer), batch_size)
        y_grids = torch.stack([s[0] for s in samples], dim=0)
        bit_labels = torch.stack([s[1] for s in samples], dim=0).float()
        return y_grids, bit_labels

    def pop_all(self):
        """Return all currently buffered items as tensors and clear buffer (for no-replay mode)."""
        if len(self._buffer) == 0:
            return None, None
        items = list(self._buffer)
        self._buffer.clear()
        y_grids = torch.stack([s[0] for s in items], dim=0)
        bit_labels = torch.stack([s[1] for s in items], dim=0).float()
        return y_grids, bit_labels

    def __len__(self) -> int:
        return len(self._buffer)

    @property
    def admission_rate(self) -> float:
        if self.total_offered == 0:
            return 0.0
        return self.total_admitted / self.total_offered


class OnlineSelfSupervisedAdaptation:
    """
    Continually fine-tunes a pretrained ResCNN demapper using LDPC-verified
    pseudo-labels without ground-truth bits during deployment.
    """

    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-4,
        update_interval: int = 16,
        mini_batch_size: int = 16,
        buffer_capacity: int = 2048,
        epsilon_thresh: float = 0.12,
        use_replay: bool = True,
        data_bit_mask: Optional[torch.Tensor] = None,
        anchor_mask: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.device = device or torch.device('cpu')
        self.update_interval = update_interval
        self.mini_batch_size = mini_batch_size
        self.use_replay = use_replay
        self.data_bit_mask = data_bit_mask.to(self.device) if data_bit_mask is not None else None
        self.anchor_mask = anchor_mask.to(self.device) if anchor_mask is not None else None

        self.model.to(self.device)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-5)
        self.criterion = nn.BCEWithLogitsLoss()

        effective_capacity = buffer_capacity if use_replay else max(mini_batch_size, update_interval)
        self.buffer = ExperienceReplayBuffer(
            capacity=effective_capacity,
            epsilon_thresh=epsilon_thresh,
        )

        # Diagnostics
        self.slots_processed = 0
        self.gradient_steps = 0
        self.admitted_history: list[bool] = []
        self.gradient_steps_history: list[int] = []
        self.disagreement_log: list[float] = []
        self.pseudo_label_accuracy_log: list[float] = []
        self.pseudo_block_exact_log: list[bool] = []
        self.loss_log: list[float] = []

    def _extract_data_llrs(self, llrs: torch.Tensor) -> torch.Tensor:
        if self.data_bit_mask is None:
            return llrs
        return llrs[:, self.data_bit_mask]

    def step(
        self,
        y_grid: torch.Tensor,
        decoded_bits: torch.Tensor,
        syndrome_zero: bool,
        true_bits: Optional[torch.Tensor] = None,
    ) -> dict:
        self.slots_processed += 1

        self.model.eval()
        with torch.no_grad():
            y_in = y_grid.unsqueeze(0).to(self.device)
            llrs = self._extract_data_llrs(self.model(y_in, anchor_mask=self.anchor_mask))
            raw_hard_bits = (llrs.squeeze(0) > 0).long().cpu()

        admitted, disagreement = self.buffer.try_admit(
            y_grid=y_grid,
            raw_hard_bits=raw_hard_bits,
            decoded_bits=decoded_bits.cpu().long(),
            syndrome_zero=syndrome_zero,
        )
        self.admitted_history.append(admitted)
        self.disagreement_log.append(disagreement)

        pseudo_acc = None
        if admitted and true_bits is not None:
            dec_cpu = decoded_bits.cpu().long()
            true_cpu = true_bits.cpu().long()
            pseudo_acc = (dec_cpu == true_cpu).float().mean().item()
            self.pseudo_label_accuracy_log.append(pseudo_acc)
            self.pseudo_block_exact_log.append(bool((dec_cpu == true_cpu).all().item()))

        loss_val = None
        if admitted and (self.buffer.total_admitted % self.update_interval == 0):
            loss_val = self._gradient_step()

        self.gradient_steps_history.append(self.gradient_steps)

        return {
            'admitted': admitted,
            'disagreement': disagreement,
            'buffer_size': len(self.buffer),
            'pseudo_label_acc': pseudo_acc,
            'loss': loss_val,
            'gradient_steps': self.gradient_steps,
        }

    def _gradient_step(self) -> Optional[float]:
        if self.use_replay:
            y_grids, bit_labels = self.buffer.sample(self.mini_batch_size)
        else:
            # No-replay mode: consume only freshly admitted frames and clear immediately
            y_grids, bit_labels = self.buffer.pop_all()

        if y_grids is None:
            return None

        self.model.train()
        y_grids = y_grids.to(self.device)
        bit_labels = bit_labels.to(self.device)

        self.optimizer.zero_grad()
        llrs = self._extract_data_llrs(self.model(y_grids, anchor_mask=self.anchor_mask))
        loss = self.criterion(llrs, bit_labels)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()

        loss_val = loss.item()
        self.loss_log.append(loss_val)
        self.gradient_steps += 1
        return loss_val

    def get_diagnostics(self) -> dict:
        avg_pseudo_acc = (
            sum(self.pseudo_label_accuracy_log) / len(self.pseudo_label_accuracy_log)
            if self.pseudo_label_accuracy_log else None
        )
        block_purity = (
            sum(self.pseudo_block_exact_log) / len(self.pseudo_block_exact_log)
            if self.pseudo_block_exact_log else None
        )
        avg_loss = (
            sum(self.loss_log[-100:]) / len(self.loss_log[-100:])
            if self.loss_log else None
        )
        return {
            'slots_processed': self.slots_processed,
            'gradient_steps': self.gradient_steps,
            'buffer_size': len(self.buffer),
            'buffer_admission_rate': self.buffer.admission_rate,
            'avg_pseudo_label_acc': avg_pseudo_acc,
            'pseudo_block_purity': block_purity,
            'avg_recent_loss': avg_loss,
        }
