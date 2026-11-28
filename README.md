# CS6886 Assignment 2: MobileNet-v2 Compression on CIFAR-10

1. Overview

This repository contains the implementation for training and compressing a MobileNet-v2 model on CIFAR-10.

The project includes:

- FP32 MobileNet-v2 baseline training
- CIFAR-10 preprocessing and augmentation
- Configurable weight and activation quantization
- Quantized-model evaluation
- Model, activation, and metadata memory analysis
- Multi-configuration compression sweep
- Weights & Biases (W&B) experiment logging
- Accuracy-compression trade-off analysis

All compression experiments use the same trained FP32 checkpoint for consistent comparison.

2. Project Structure

CS6886_Assignment2_MobileNetV2/
│
├── cs25m537_Assignment2.ipynb
│
├── mobilenetv2.py
├── dataloader.py
├── train.py
├── utils.py
├── quantize.py
├── test.py
├── memory_analysis.py
├── q3_sweep.py
├── README.md
│
├── checkpoints/
│   └── mobilenetv2_cifar10_best.pth
│
└── results/
    ├── mobilenetv2_training_history.csv
    ├── mobilenetv2_loss_curve.png
    ├── mobilenetv2_accuracy_curve.png
    ├── figure3_confusion_matrix.png
    ├── failure_modes.csv
    ├── q2_summary.csv
    ├── q3_compression_sweep_final.csv
    └── final_selected_configuration.csv

cs25m537_Assignment2.ipynb - Complete Google Colab workflow, experiment execution, generated outputs, plots, and analysis
mobilenetv2.py- MobileNet-v2 architecture adapted for CIFAR-10 
dataloader.py - CIFAR-10 preprocessing, augmentation, and DataLoader creation 
train.py - FP32 baseline training and checkpoint generation 
utils.py - Common training and evaluation utilities 
quantize.py - Configurable weight and activation quantization 
test.py - Evaluation of an individual quantized configuration 
memory_analysis.py - Weight, activation, metadata, and in-memory compression analysis 
q3_sweep.py - Nine-configuration quantization sweep and automatic result selection 
README.md - Environment, dependency, execution, and reproducibility information 

The repository includes an executed Google Colab notebook containing the end-to-end experimental workflow used for the submitted results.

The notebook demonstrates:

- project/environment setup;
- FP32 baseline verification;
- training-history and curve generation;
- confusion-matrix and failure-mode analysis;
- configurable quantization;
- W8/A8 Q2 evaluation;
- weight and activation memory analysis;
- the nine-run Q3 compression sweep;
- automatic best-configuration selection; and
- Weights & Biases experiment visualization.

Generated files are stored in:

- checkpoints/
- results/

3. Environment

The experiments were executed in Google Colab using PyTorch with CUDA GPU acceleration.

To run the final environment follows python packages and GPU are used.

Python: 3.13.16
PyTorch: 2.14.1+cu130
Torchvision: 0.29.1+cu130
NumPy: 2.4.6
Pandas: 2.2.3
scikit-learn: 1.6.1
Matplotlib: 3.10.0
wandb: 0.28.1
GPU: Tesla T4


4. Reproducibility Configuration

The primary experimental settings are:

| Parameter | Value |
| Random seed | 42 |
| Dataset | CIFAR-10 |
| Number of classes | 10 |
| Training batch size | 128 |
| Evaluation batch size | 128 |
| Training epochs | 50 |
| Initial learning rate | 0.07 |
| MobileNet-v2 width multiplier | 1.0 |
| Dropout | 0.2 |
| Activation calibration batches | 20 |

5. Dataset and Preprocessing

CIFAR-10 is downloaded automatically using Torchvision.

Training preprocessing includes:

- Random crop with padding
- Random horizontal flip
- CIFAR-10 augmentation policy
- Tensor conversion
- CIFAR-10 normalization
- Cutout

Test preprocessing uses deterministic tensor conversion and normalization.

No manual dataset download is required.

6. FP32 Baseline Training

Train the FP32 MobileNet-v2 baseline using:

python train.py --epochs 50 --batch_size 128 --learning_rate 0.07 --width_mult 1.0 --dropout 0.2 --seed 42

The best model checkpoint is stored at:
checkpoints/mobilenetv2_cifar10_best.pth
Q2-Q4 experiments can reuse the checkpoints without retraining the FP32 model.

7. Individual Quantization Evaluation

Evaluate an 8-bit weight / 8-bit activation configuration using:
python test.py --weight_quant_bits 8 --activation_quant_bits 8 --calibration_batches 20

Example for W6/A8:
python test.py --weight_quant_bits 6 --activation_quant_bits 8 --calibration_batches 20

8. Compression Sweep

Run the complete Q3 sweep using:

python q3_sweep.py

The sweep evaluates nine configurations:

- W8/A8
- W8/A6
- W8/A4
- W6/A8
- W6/A6
- W6/A4
- W4/A8
- W4/A6
- W4/A4

For every configuration, the script:

1. Loads the trained FP32 checkpoint.
2. Applies the requested weight and activation bit widths.
3. Calibrates activation quantizers using 20 training batches.
4. Evaluates Top-1 accuracy on the CIFAR-10 test set.
5. Calculates accuracy degradation relative to the runtime FP32 baseline.
6. Calculates compressed model memory.
7. Measures peak activation representation during single-image inference.
8. Accounts for quantization metadata.
9. Calculates model, activation, and overall compression ratios.

The current sweep is saved to:

results/q3_compression_sweep_final.csv

The automatically selected configuration is saved to:

results/final_selected_configuration.csv

The preferred configuration is selected as the configuration with the highest overall compression among runs satisfying the configured accuracy-degradation limit (1 percentage point).

9. Memory Analysis

The in-memory compression estimate includes:

- Quantized Conv2d and Linear weight representation
- Remaining FP32 parameters
- Applicable FP32 biases
- BatchNorm parameters and running statistics
- Weight quantization scale and zero point
- Activation quantization scale and zero point
- Peak activation representation

Activation memory is measured using forward hooks during single-image inference. The largest observed input/output activation tensor among the quantized Conv2d and Linear layers is used as the peak activation-memory requirement.

The reported compression values represent an estimated packed in-memory implementation. Saved *.pth checkpoint size is not used as the compression metric.

10. Weights & Biases (W&B)

The nine Q3 quantization experiments are logged to Weights & Biases for visualization and comparison.

Authentication

Authenticate interactively before uploading results:

`wandb.login()`

The W&B API key is entered interactively and is not stored in or committed to the GitHub repository.

Experiment Tracking

Each W&B run records:

- Weight bit width
- Activation bit width
- FP32 baseline accuracy
- Quantized Top-1 accuracy
- Accuracy degradation
- Model compression ratio
- Activation compression ratio
- Overall compression ratio
- Estimated in-memory size

Parallel Coordinates Visualization

The Q3 runs are compared using a W&B Parallel Coordinates chart with the following dimensions:

- `weight_bits`
- `activation_bits`
- `top1_accuracy`
- `accuracy_drop_pp`
- `model_compression_ratio`
- `activation_compression_ratio`
- `overall_compression_ratio`
- `estimated_model_size_mib`

The visualization is used to identify the compression-accuracy trade-off across the evaluated configurations.

Reproducing the W&B Results

1. Run `python q3_sweep.py`.
2. Load `results/q3_compression_sweep_final.csv`.
3. Authenticate using `wandb.login()`.
4. Upload the nine Q3 configurations to W&B.
5. Create a Parallel Coordinates panel using the dimensions listed above.

The W&B project used for the submitted experiment is:

`cs6886-mobilenetv2-compression-final`

11. Main Generated Outputs

Typical result files include:

results/
├── mobilenetv2_training_history.csv
├── failure_modes.csv
├── q2_summary.csv
├── q3_compression_sweep_final.csv
├── final_selected_configuration.csv

The report additionally contains:

- Training/test loss curve
- Training/test Top-1 accuracy curve
- CIFAR-10 confusion matrix
- W&B Parallel Coordinates visualization

12. Recommended Reproduction Sequence

1. Clone the repository.
2. Create a Python environment compatible with the versions listed in Section 3.
3. Run `train.py` to generate the FP32 checkpoint, or reuse the supplied checkpoint if permitted.
4. Run `test.py` to reproduce an individual quantization configuration.
5. Run `q3_sweep.py` to reproduce the nine compression experiments.
6. Inspect the generated CSV files in `results/`.
7. Log the generated Q3 results to W&B and recreate the Parallel Coordinates visualization.

All reported experimental values are obtained from program execution and generated result files rather than manually hard-coded in the source code.

13. Repository Link

GitHub repository:

https://github.com/Student-gif-spec/System_Engg_Deep_Learning_Assignment2_CS25M537

14. Notes

- The FP32 baseline checkpoint should remain unchanged when comparing quantization configurations.
- The final compression scripts use fake quantization to evaluate the numerical impact of reduced precision.
- The memory calculations estimate the storage required by the packed reduced-precision representation rather than the physical FP32 tensors used internally by PyTorch fake-quantized execution.
- For reproducibility, retain the final CSV files and W&B experiment configuration used for the submitted report.
