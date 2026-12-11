# Model Card — VisionOps CIFAR-10 ResNet18

## Intended use
Educational demonstration of a computer-vision training and serving workflow.

## Model
- Architecture: ResNet18
- Task: 10-class image classification
- Dataset: CIFAR-10 via TorchVision
- Input preprocessing: resize to 96×96, tensor conversion, CIFAR-10 normalization

## Classes
Airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.

## Limitations
- The model is not trained for CCTV, industrial inspection, safety monitoring, or other Rime customer use cases.
- No benchmark values are published in this repository because training has not yet been executed and measured as part of this handoff.
- CIFAR-10's small natural images differ from real operational camera streams.
- The simple brightness drift signal is not a validated model-quality metric.

## Evaluation required before use
Run training and report held-out test accuracy, per-class precision/recall, confusion matrix, latency, throughput, hardware, image size, and test conditions. Do not use this model for high-stakes or production decisions.
