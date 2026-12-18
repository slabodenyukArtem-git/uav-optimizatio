"""Model quantization for embedded device optimization."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional
import numpy as np


class QuantizationType(Enum):
    """Types of quantization."""
    INT8 = "int8"
    FP16 = "fp16"
    INT4 = "int4"
    CUSTOM = "custom"


@dataclass
class ModelConfig:
    """Configuration for a neural network model."""
    name: str
    input_shape: tuple = (224, 224, 3)
    num_layers: int = 10
    num_parameters: int = 1000000  # ~1M parameters
    original_latency_ms: float = 100.0  # ms on reference hardware
    original_accuracy: float = 0.85  # classification accuracy
    original_size_mb: float = 4.0  # model size in MB


@dataclass
class QuantizedModel:
    """Result of quantizing a model."""
    original_config: ModelConfig
    quantization_type: QuantizationType
    quantized_size_mb: float
    accuracy_drop: float  # reduction in accuracy
    latency_ms: float
    speedup_factor: float
    size_reduction_factor: float
    weight_statistics: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "model_name": self.original_config.name,
            "quantization_type": self.quantization_type.value,
            "original_size_mb": self.original_config.original_size_mb,
            "quantized_size_mb": round(self.quantized_size_mb, 2),
            "size_reduction": round(self.size_reduction_factor, 2),
            "original_latency_ms": self.original_config.original_latency_ms,
            "quantized_latency_ms": round(self.latency_ms, 2),
            "speedup_factor": round(self.speedup_factor, 2),
            "original_accuracy": self.original_config.original_accuracy,
            "quantized_accuracy": round(self.original_config.original_accuracy - self.accuracy_drop, 4),
            "accuracy_drop": round(self.accuracy_drop, 4),
        }


class Quantizer:
    """
    Simulates model quantization for embedded devices.

    Supports INT8, FP16, INT4, and custom quantization.
    Simulates the effects of quantization on model size,
    latency, and accuracy.
    """

    # Realistic quantization parameters based on Jetson Nano benchmarks
    QUANTIZATION_PARAMS = {
        QuantizationType.INT8: {
            "size_reduction": 4.0,
            "latency_reduction": 2.5,
            "accuracy_drop_per_bit": 0.005,
            "min_latency_ms": 15.0,
        },
        QuantizationType.FP16: {
            "size_reduction": 2.0,
            "latency_reduction": 1.5,
            "accuracy_drop_per_bit": 0.001,
            "min_latency_ms": 40.0,
        },
        QuantizationType.INT4: {
            "size_reduction": 8.0,
            "latency_reduction": 4.0,
            "accuracy_drop_per_bit": 0.015,
            "min_latency_ms": 8.0,
        },
    }

    def __init__(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            np.random.seed(seed)

    def quantize_model(
        self,
        model_config: ModelConfig,
        quantization_type: QuantizationType = QuantizationType.INT8,
        per_channel: bool = True,
        calibration_samples: int = 100,
    ) -> QuantizedModel:
        """
        Quantize a model for embedded deployment.

        Args:
            model_config: Original model configuration
            quantization_type: Type of quantization
            per_channel: Use per-channel quantization (more accurate)
            calibration_samples: Number of calibration samples

        Returns:
            QuantizedModel with optimization results
        """
        params = self.QUANTIZATION_PARAMS.get(quantization_type)
        if params is None:
            params = {
                "size_reduction": 2.0,
                "latency_reduction": 1.5,
                "accuracy_drop_per_bit": 0.005,
                "min_latency_ms": 30.0,
            }

        # Calculate quantized size
        quantized_size = model_config.original_size_mb / params["size_reduction"]
        if per_channel:
            # Per-channel quantization is slightly larger but more accurate
            quantized_size *= 1.05

        # Calculate accuracy drop
        if quantization_type == QuantizationType.INT8:
            bits = 8
        elif quantization_type == QuantizationType.INT4:
            bits = 4
        else:
            bits = 16

        accuracy_drop = params["accuracy_drop_per_bit"] * (16 - bits)
        if per_channel:
            accuracy_drop *= 0.7  # Per-channel reduces accuracy loss
        # Add small random variation
        accuracy_drop += np.random.uniform(-0.005, 0.005)
        accuracy_drop = max(0.0, accuracy_drop)

        # Calculate quantized latency
        quantized_latency = model_config.original_latency_ms / params["latency_reduction"]
        quantized_latency = max(quantized_latency, params["min_latency_ms"])

        speedup = model_config.original_latency_ms / quantized_latency if quantized_latency > 0 else 1.0
        size_reduction = model_config.original_size_mb / quantized_size if quantized_size > 0 else 1.0

        # Simulate weight statistics
        num_params = model_config.num_parameters
        weight_range = np.random.uniform(0.01, 0.1, num_params // 1000)

        return QuantizedModel(
            original_config=model_config,
            quantization_type=quantization_type,
            quantized_size_mb=round(quantized_size, 2),
            accuracy_drop=round(accuracy_drop, 4),
            latency_ms=round(quantized_latency, 2),
            speedup_factor=round(speedup, 2),
            size_reduction_factor=round(size_reduction, 2),
            weight_statistics={
                "mean_weight": round(float(np.mean(weight_range)), 6),
                "std_weight": round(float(np.std(weight_range)), 6),
                "num_calibration_samples": calibration_samples,
            },
        )

    def compare_quantization_types(
        self,
        model_config: ModelConfig,
    ) -> Dict[QuantizationType, QuantizedModel]:
        """Compare all quantization types for a model."""
        results = {}
        for qtype in [QuantizationType.INT8, QuantizationType.FP16, QuantizationType.INT4]:
            results[qtype] = self.quantize_model(model_config, qtype)
        return results

    def find_optimal_quantization(
        self,
        model_config: ModelConfig,
        max_accuracy_drop: float = 0.02,
        min_speedup: float = 2.0,
    ) -> Optional[QuantizedModel]:
        """Find the best quantization type within accuracy constraints."""
        results = self.compare_quantization_types(model_config)

        best = None
        for qtype, qmodel in results.items():
            if (qmodel.accuracy_drop <= max_accuracy_drop and
                    qmodel.speedup_factor >= min_speedup):
                if best is None or qmodel.latency_ms < best.latency_ms:
                    best = qmodel

        return best
