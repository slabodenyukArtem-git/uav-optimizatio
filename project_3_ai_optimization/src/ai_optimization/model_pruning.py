"""Model pruning for embedded device optimization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional
import numpy as np


@dataclass
class PrunedModel:
    """Result of pruning a model."""
    original_parameters: int
    pruned_parameters: int
    sparsity_ratio: float
    latency_ms: float
    original_latency_ms: float
    accuracy_after_pruning: float
    original_accuracy: float
    speedup_factor: float
    pruning_method: str = "structured"
    accuracy_drop: float = 0.0

    def to_dict(self) -> dict:
        return {
            "original_parameters": self.original_parameters,
            "pruned_parameters": self.pruned_parameters,
            "sparsity_ratio": round(self.sparsity_ratio, 4),
            "original_latency_ms": self.original_latency_ms,
            "pruned_latency_ms": round(self.latency_ms, 2),
            "speedup_factor": round(self.speedup_factor, 2),
            "original_accuracy": self.original_accuracy,
            "accuracy_after_pruning": round(self.accuracy_after_pruning, 4),
            "accuracy_drop": round(self.original_accuracy - self.accuracy_after_pruning, 4),
        }


class Pruner:
    """
    Simulates structured model pruning for embedded devices.

    Removes entire channels/filters to reduce model size and latency.
    """

    def __init__(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            np.random.seed(seed)

    def prune_model(
        self,
        original_parameters: int,
        original_latency_ms: float,
        original_accuracy: float,
        sparsity: float = 0.5,
        pruning_method: str = "structured",
    ) -> PrunedModel:
        """
        Prune a model to achieve target sparsity.

        Args:
            original_parameters: Number of parameters in original model
            original_latency_ms: Inference latency before pruning
            original_accuracy: Classification accuracy before pruning
            sparsity: Target sparsity ratio (0.0 to 0.9)
            pruning_method: Type of pruning ("structured" or "unstructured")

        Returns:
            PrunedModel with optimization results
        """
        sparsity = max(0.0, min(0.9, sparsity))

        # Calculate pruned parameters
        pruned_parameters = int(original_parameters * (1 - sparsity))

        # Calculate latency improvement (structured pruning gives better speedup)
        if pruning_method == "structured":
            # Structured pruning removes entire filters, better for hardware
            latency_improvement = 1 + sparsity * 0.8
        else:
            # Unstructured pruning has less latency benefit
            latency_improvement = 1 + sparsity * 0.4

        pruned_latency = original_latency_ms / latency_improvement

        # Calculate accuracy drop (more aggressive pruning = more accuracy loss)
        accuracy_drop = sparsity ** 1.5 * 0.3  # Non-linear accuracy loss
        accuracy_drop += np.random.uniform(-0.005, 0.005)
        accuracy_drop = max(0.0, min(0.5, accuracy_drop))

        accuracy_after = original_accuracy - accuracy_drop

        speedup = original_latency_ms / pruned_latency if pruned_latency > 0 else 1.0

        return PrunedModel(
            original_parameters=original_parameters,
            pruned_parameters=pruned_parameters,
            sparsity_ratio=round(sparsity, 4),
            latency_ms=round(pruned_latency, 2),
            original_latency_ms=original_latency_ms,
            accuracy_after_pruning=round(accuracy_after, 4),
            original_accuracy=original_accuracy,
            speedup_factor=round(speedup, 2),
            pruning_method=pruning_method,
            accuracy_drop=round(accuracy_drop, 4),
        )

    def find_optimal_sparsity(
        self,
        original_parameters: int,
        original_latency_ms: float,
        original_accuracy: float,
        max_accuracy_drop: float = 0.02,
    ) -> PrunedModel:
        """Find the sparsity that maximizes speedup within accuracy constraints."""
        best = None
        for sparsity in np.arange(0.1, 0.8, 0.05):
            result = self.prune_model(
                original_parameters,
                original_latency_ms,
                original_accuracy,
                sparsity=sparsity,
            )
            if result.accuracy_after_pruning >= original_accuracy - max_accuracy_drop:
                if best is None or result.speedup_factor > best.speedup_factor:
                    best = result
        return best

    def compare_pruning_methods(
        self,
        original_parameters: int,
        original_latency_ms: float,
        original_accuracy: float,
        sparsity: float = 0.5,
    ) -> Dict[str, PrunedModel]:
        """Compare structured vs unstructured pruning."""
        return {
            "structured": self.prune_model(
                original_parameters, original_latency_ms, original_accuracy,
                sparsity, "structured",
            ),
            "unstructured": self.prune_model(
                original_parameters, original_latency_ms, original_accuracy,
                sparsity, "unstructured",
            ),
        }
