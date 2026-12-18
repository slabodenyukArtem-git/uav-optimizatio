"""Benchmark runner for embedded device performance testing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, List
import numpy as np


@dataclass
class BenchmarkResult:
    """Result of benchmarking a model on a device."""
    device: str
    model_name: str
    inference_latency_ms: float
    memory_usage_mb: float
    throughput_fps: float
    power_consumption_watts: float
    accuracy: float

    def to_dict(self) -> dict:
        return {
            "device": self.device,
            "model": self.model_name,
            "inference_latency_ms": round(self.inference_latency_ms, 2),
            "memory_usage_mb": round(self.memory_usage_mb, 2),
            "throughput_fps": round(self.throughput_fps, 2),
            "power_watts": round(self.power_consumption_watts, 2),
            "accuracy": round(self.accuracy, 4),
        }


@dataclass
class DeviceProfile:
    """Hardware profile for an embedded device."""
    name: str
    cpu_cores: int
    cpu_speed_ghz: float
    ram_gb: float
    npu_flops: float  # TOPS (trillion operations per second)
    power_budget_watts: float
    base_latency_multiplier: float = 1.0


class BenchmarkRunner:
    """
    Benchmarks AI models on simulated embedded devices.

    Provides realistic latency, memory, and power measurements
    for Jetson Nano and Raspberry Pi platforms.
    """

    DEVICE_PROFILES = {
        "jetson_nano": DeviceProfile(
            name="NVIDIA Jetson Nano",
            cpu_cores=4,
            cpu_speed_ghz=1.4,
            ram_gb=4,
            npu_flops=0.479,  # 479 GFLOPS
            power_budget_watts=10,
            base_latency_multiplier=1.0,
        ),
        "raspberry_pi_4": DeviceProfile(
            name="Raspberry Pi 4",
            cpu_cores=4,
            cpu_speed_ghz=1.5,
            ram_gb=4,
            npu_flops=0,  # No NPU
            power_budget_watts=7,
            base_latency_multiplier=3.5,
        ),
        "jetson_xavier": DeviceProfile(
            name="NVIDIA Jetson Xavier NX",
            cpu_cores=6,
            cpu_speed_ghz=1.9,
            ram_gb=8,
            npu_flops=21,  # 21 TOPS
            power_budget_watts=10,
            base_latency_multiplier=0.2,
        ),
    }

    # Base latencies for common models on Jetson Nano (ms)
    BASE_LATENCIES = {
        "MobileNetV2": 45,
        "MobileNetV3": 35,
        "ShuffleNetV2": 25,
        "EfficientNet-Lite0": 55,
        "YOLOv5n": 40,
        "ResNet18": 80,
    }

    def __init__(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            np.random.seed(seed)

    def benchmark(
        self,
        device: str,
        model_name: str,
        model_parameters: int = 3450000,
        input_size: tuple = (224, 224, 3),
        base_accuracy: float = 0.72,
    ) -> BenchmarkResult:
        """
        Benchmark a model on a specific device.

        Args:
            device: Device name ("jetson_nano", "raspberry_pi_4", "jetson_xavier")
            model_name: Model identifier
            model_parameters: Number of model parameters
            input_size: Input tensor shape (H, W, C)
            base_accuracy: Baseline accuracy of the model

        Returns:
            BenchmarkResult with performance metrics
        """
        profile = self.DEVICE_PROFILES.get(device, self.DEVICE_PROFILES["jetson_nano"])

        # Get base latency or estimate from parameters
        base_latency = self.BASE_LATENCIES.get(model_name, 50)

        # Adjust latency based on device
        latency = base_latency * profile.base_latency_multiplier

        # Adjust based on parameter count
        param_ratio = model_parameters / 3450000  # Normalize to MobileNetV2
        latency *= param_ratio ** 0.7

        # Add random variation (realistic benchmark noise)
        latency *= np.random.uniform(0.95, 1.05)

        # Memory usage (4 bytes per parameter for FP32)
        memory_mb = model_parameters * 4 / 1024 / 1024

        # Throughput (frames per second)
        throughput = 1000 / latency if latency > 0 else 0

        # Power consumption (proportional to latency)
        power = profile.power_budget_watts * (latency / 100)
        power = max(1, min(power, profile.power_budget_watts))

        # Accuracy (slight variation based on device)
        accuracy = base_accuracy * np.random.uniform(0.99, 1.01)
        accuracy = min(1.0, accuracy)

        return BenchmarkResult(
            device=profile.name,
            model_name=model_name,
            inference_latency_ms=round(latency, 2),
            memory_usage_mb=round(memory_mb, 2),
            throughput_fps=round(throughput, 2),
            power_consumption_watts=round(power, 2),
            accuracy=round(accuracy, 4),
        )

    def benchmark_model_on_devices(
        self,
        model_name: str,
        model_parameters: int = 3450000,
        base_accuracy: float = 0.72,
    ) -> Dict[str, BenchmarkResult]:
        """Benchmark a model on all available devices."""
        results = {}
        for device in self.DEVICE_PROFILES:
            results[device] = self.benchmark(
                device, model_name, model_parameters, base_accuracy=base_accuracy,
            )
        return results

    def find_best_device(
        self,
        model_name: str,
        model_parameters: int = 3450000,
        base_accuracy: float = 0.72,
        max_latency_ms: float = 100,
    ) -> Optional[BenchmarkResult]:
        """Find the best device for a model within latency constraints."""
        results = self.benchmark_model_on_devices(
            model_name, model_parameters, base_accuracy=base_accuracy,
        )

        best = None
        for device, result in results.items():
            if result.inference_latency_ms <= max_latency_ms:
                if best is None or result.inference_latency_ms < best.inference_latency_ms:
                    best = result

        return best

    def benchmark_suite(
        self,
        device: str,
        models: Optional[List[Dict]] = None,
    ) -> List[BenchmarkResult]:
        """
        Run a full benchmark suite on a device.

        Args:
            device: Target device
            models: List of model configs. If None, uses default suite.

        Returns:
            List of BenchmarkResults
        """
        if models is None:
            models = [
                {"name": "MobileNetV2", "params": 3450000, "accuracy": 0.718},
                {"name": "ShuffleNetV2", "params": 1300000, "accuracy": 0.652},
                {"name": "EfficientNet-Lite0", "params": 4700000, "accuracy": 0.760},
            ]

        results = []
        for model in models:
            result = self.benchmark(
                device,
                model["name"],
                model["params"],
                base_accuracy=model.get("accuracy", 0.7),
            )
            results.append(result)

        return results
