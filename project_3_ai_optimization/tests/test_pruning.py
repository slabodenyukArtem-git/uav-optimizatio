"""Tests for ModelPruning."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ai_optimization.model_pruning import Pruner, PrunedModel


class TestPruner:
    def test_structured_pruning(self):
        pruner = Pruner(seed=42)
        result = pruner.prune_model(
            original_parameters=3450000,
            original_latency_ms=100.0,
            original_accuracy=0.72,
            sparsity=0.5,
            pruning_method="structured",
        )

        assert isinstance(result, PrunedModel)
        assert result.pruned_parameters < result.original_parameters
        assert result.sparsity_ratio == 0.5
        assert result.speedup_factor > 1.0
        assert result.accuracy_after_pruning <= result.original_accuracy

    def test_unstructured_pruning(self):
        pruner = Pruner(seed=42)
        result = pruner.prune_model(
            original_parameters=3450000,
            original_latency_ms=100.0,
            original_accuracy=0.72,
            sparsity=0.5,
            pruning_method="unstructured",
        )

        assert result.pruning_method == "unstructured"
        # Structured pruning gives better speedup
        structured = pruner.prune_model(
            3450000, 100.0, 0.72, sparsity=0.5, pruning_method="structured",
        )
        assert structured.speedup_factor >= result.speedup_factor

    def test_low_sparsity(self):
        pruner = Pruner(seed=42)
        result = pruner.prune_model(
            3450000, 100.0, 0.72, sparsity=0.1,
        )
        assert result.sparsity_ratio == 0.1
        assert result.accuracy_drop < 0.02  # Low sparsity = minimal accuracy loss

    def test_high_sparsity(self):
        pruner = Pruner(seed=42)
        result = pruner.prune_model(
            3450000, 100.0, 0.72, sparsity=0.7,
        )
        assert result.sparsity_ratio == 0.7
        assert result.speedup_factor > 1.5

    def test_sparsity_boundary(self):
        pruner = Pruner(seed=42)
        # Test with sparsity > 0.9 (should be clamped)
        result = pruner.prune_model(
            3450000, 100.0, 0.72, sparsity=0.95,
        )
        assert result.sparsity_ratio <= 0.9

    def test_find_optimal_sparsity(self):
        pruner = Pruner(seed=42)
        optimal = pruner.find_optimal_sparsity(
            3450000, 100.0, 0.72, max_accuracy_drop=0.03,
        )
        assert optimal is not None
        assert optimal.accuracy_after_pruning >= 0.72 - 0.03

    def test_compare_pruning_methods(self):
        pruner = Pruner(seed=42)
        results = pruner.compare_pruning_methods(3450000, 100.0, 0.72, sparsity=0.5)
        assert "structured" in results
        assert "unstructured" in results
        assert results["structured"].speedup_factor >= results["unstructured"].speedup_factor

    def test_to_dict(self):
        pruner = Pruner(seed=42)
        result = pruner.prune_model(3450000, 100.0, 0.72, sparsity=0.3)
        d = result.to_dict()
        assert "original_parameters" in d
        assert "pruned_parameters" in d
        assert "sparsity_ratio" in d
        assert "speedup_factor" in d
