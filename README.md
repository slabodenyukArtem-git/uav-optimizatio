# UAV AI Model Optimization

AI model optimization for embedded devices (Jetson Nano, Raspberry Pi).

## Features
- Model quantization (INT8, FP16, INT4)
- Structured model pruning
- Architecture search (MobileNet, ShuffleNet, EfficientNet)
- Benchmark runner for embedded devices
- Inference latency down to 50ms

## Installation
```powershell
pip install numpy scipy scikit-learn
```

## Usage
```powershell
python -m pytest tests/ -v
```

## Tests
22 tests passing.
