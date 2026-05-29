# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a federated learning research codebase implementing 23+ FL algorithms for Non-IID data scenarios. The main contribution is **FedDC** (Federated Learning with Local-drift Decoupling and Correction), but the codebase serves as a comprehensive benchmark for comparing many FL methods across multiple datasets (MNIST, CIFAR10/100, FEMNIST, Shakespeare, Tiny ImageNet, etc.).

## Quick Start Commands

```bash
# Install dependencies (Python 3.11 + CUDA 12.8 recommended)
pip install -r requirements.txt
# Note: torch and torchvision should already be installed; if not:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# Run experiments on different datasets
python example_code_mnist.py
python example_code_cifar10.py
python example_code_cifar100.py

# Or use the interactive menu launcher (supports batch running multiple experiments)
python main.py

# Visualize training curves and compare methods
python view_image.py  # Edit METHOD_NAME and DATASET_NAME at the top of the file first
python test_viewer.py  # Test the visualization tool

# View results in TensorBoard
tensorboard --logdir=./Folder/Runs_[experiment_name]
# Then navigate to http://localhost:6006/

# Clean all generated data and models (for fresh experiments)
rm -rf Folder/  # Linux/Mac
rmdir /s /q Folder  # Windows
```

## Architecture Overview

### Entry Points
- `example_code_*.py` - Self-contained experiment scripts for each dataset
- Each script configures: dataset partitioning, model architecture, hyperparameters, and which FL methods to run

### Core Modules

**`utils_general.py`** - Central utilities hub containing:
- Device configuration (CUDA setup via `CUDA_VISIBLE_DEVICES` environment variable at lines 14-15)
- Common model operations (`get_mdl_params()`, `param_to_vector()`, `avg_models()`)
- Evaluation function `get_acc_loss()` for computing model accuracy and loss
- TensorBoard logging utilities via `SummaryWriter` with `create_summary_writer()`
- Shared data structures for performance tracking (`METHOD_PERFORMANCE_REGISTRY`)
- `generate_valid_suffix()` for creating reproducible experiment identifiers
- `save_last_window_stats()` for computing last-100-round metrics
- `plot_method_metric()` for visualizing performance across methods

**`main.py`** - Interactive experiment launcher:
- Provides menu-driven interface for selecting and running experiments
- Supports batch execution (e.g., run multiple datasets sequentially)
- Handles UTF-8 encoding for Windows environments
- Available experiments: CIFAR-10, CIFAR-100, Tiny ImageNet, Office Home

**`view_image.py`** - Training curve visualization tool:
- Automatically finds model paths using smart pattern matching
- Loads performance data from multiple file formats
- Supports single-method or multi-method comparison plots
- Generates statistics (final accuracy, best accuracy, improvement metrics)
- Configure by editing `METHOD_NAME` (single string or list) and `DATASET_NAME` at the top of the file

**`test_viewer.py`** - Testing utility for the visualization tool

**`utils_libs.py`** - Core library imports (torch, numpy, scipy, sklearn, etc.)

**`Data/utils_dataset.py`** - Dataset handling:
- `DatasetObject` class (line 18) - Main interface for data partitioning
- Supports IID, Dirichlet, pathological, and unbalanced distributions
- Automatic data downloading and caching to `Folder/Data/`
- Creates client data partitions with `clnt_x` and `clnt_y` attributes
- Supported datasets: MNIST, CIFAR10, CIFAR100, SVHN, Tiny ImageNet, FEMNIST, Shakespeare, fer2013, sports, MVAD-AD

**`Model/utils_models.py`** - Model architectures:
- `client_model(model_name)` - Factory function for creating models
- Model naming convention: `{dataset}_{architecture}` (e.g., `mnist_2NN`, `cifar10_LeNet`, `cifar100_LeNet`)
- Supports: 2NN (MNIST), LeNet, ResNet18, ViT (Tiny ImageNet)

**`Methods/`** - FL algorithm implementations:
- Each file implements one method with signature: `train_MethodName(data_obj, act_prob, learning_rate, batch_size, epoch, com_amount, print_per, weight_decay, model_func, init_model, sch_step, sch_gamma, save_period, suffix='', trial=True, data_path='', rand_seed=0, lr_decay_per_round=1, ...)`
- All methods return: `[avg_cld_mdls, tst_cur_cld_perf]` where:
  - `avg_cld_mdls`: List of aggregated global models (one per communication round)
  - `tst_cur_cld_perf`: Performance tracking array `[round_index, [loss, accuracy]]`
- Methods are automatically imported via `Methods/__init__.py` - use `from Methods import *` to import all
- Use `generate_valid_suffix()` to create log directory names
- Use `create_summary_writer()` to initialize TensorBoard logging
- Many methods also implement inner `train_model_*()` functions for local client training

**`optimizer/`** - Custom optimizers:
- Adan, SAM, ESAM, TSAM, DRegSAM, LESAM, LESAM_D, LESAM_S, GAM, GAM_KL

### Data Flow Pattern

1. **Initialization**: `DatasetObject` partitions data among clients, stores in `clnt_x`/`clnt_y`
2. **Training Loop** (per communication round):
   - Sample active clients (controlled by `act_prob`)
   - Each client trains locally on their data using `weight_list` for aggregation weights
   - Server aggregates client updates (typically weighted by data size)
   - Global model distributed back to clients
3. **Logging**: Results saved to `Folder/Model/` and TensorBoard logs in `Folder/Runs_/`
4. **Checkpointing**: Models saved every `save_period` rounds, auto-resumes if interrupted

### Common Configuration Patterns

**Data Distribution Configuration**:
```python
# IID, balanced
data_obj = DatasetObject(dataset='CIFAR10', n_client=100, seed=17, rule='iid', unbalanced_sgm=0, data_path=data_path)

# Dirichlet Non-IID (alpha controls heterogeneity - lower = more heterogeneous)
data_obj = DatasetObject(dataset='CIFAR10', n_client=100, seed=47, rule='Dirichlet', rule_arg=0.3, unbalanced_sgm=0, data_path=data_path)

# Unbalanced data (sigma controls degree of imbalance)
data_obj = DatasetObject(dataset='CIFAR10', n_client=100, seed=23, rule='iid', unbalanced_sgm=0.3, data_path=data_path)
```

**Note**: Some example scripts contain a typo `'Drichlet'` (should be `'Dirichlet'`). Always use the correct spelling `'Dirichlet'` in your code.

**Model Initialization Pattern**:
```python
model_func = lambda: client_model(model_name)
init_model = model_func()
torch.manual_seed(37)  # Fix seed for reproducibility
# Save or load initial model for fair comparison across methods
model_path = f'{data_path}Model/{data_obj.name}/{model_name}_init_mdl.pt'
if not os.path.exists(model_path):
    os.makedirs(f'{data_path}Model/{data_obj.name}/', exist_ok=True)
    torch.save(init_model.state_dict(), model_path)
else:
    init_model.load_state_dict(torch.load(model_path))
```

**Key Hyperparameters**:
- `com_amount` - Number of communication rounds (e.g., 1600 for CIFAR, 10-100 for quick tests)
- `epoch` - Local training epochs per round (typically 5)
- `act_prob` - Client participation rate (e.g., 0.02 = 2% of clients per round, ~10 clients for n_client=500)
- `batch_size` - Local batch size (typically 50)
- `learning_rate` - Learning rate (typically 0.1, can decay via `lr_decay_per_round`)
- `weight_decay` - L2 regularization (typically 1e-3)
- `alpha_coef` - Proximal term coefficient (used by FedProx, FedDyn, etc.)
- `save_period` - How often to save model checkpoints
- `print_per` - Logging frequency
- `sch_step` - Learning rate scheduler step (default: 1 for no scheduling)
- `sch_gamma` - Learning rate decay multiplier (default: 1 for no decay)
- `lr_decay_per_round` - Per-round learning rate decay multiplier (e.g., 0.998 = 0.2% decay per round)

**Extracting Last-100-Round Results** (common in paper evaluation):
```python
start_round = max(0, com_amount - 100)
last_100_acc = [tst_cur_cld_perf[i][1] for i in range(start_round, com_amount)]
mean_acc = np.mean(last_100_acc)
var_acc = np.var(last_100_acc)
```

## Adding a New FL Method

1. Create `Methods/utils_methods_YourMethod.py`
2. Implement training function with standard signature:
   ```python
   def train_YourMethod(data_obj, act_prob, learning_rate, batch_size, epoch,
                        com_amount, print_per, weight_decay, model_func, init_model,
                        sch_step, sch_gamma, save_period, suffix='', trial=True,
                        data_path='', rand_seed=0, lr_decay_per_round=1,
                        ...your_method_specific_params...):
   ```
3. Use standard patterns:
   - `generate_valid_suffix()` to create experiment identifiers
   - `create_summary_writer()` for TensorBoard logging
   - `get_acc_loss()` for evaluation (with `dataset_name` parameter matching data_obj.dataset)
   - `avg_models(mdl, clnt_models, weight_list)` for model aggregation
   - `get_mdl_params()` to extract model parameters as vectors
   - Return `[avg_cld_mdls, tst_cur_cld_perf]`
4. Add import and export to `Methods/__init__.py`:
   - Add import statement: `from .utils_methods_YourMethod import train_YourMethod`
   - Add to `__all__` list: `'train_YourMethod'`
5. Call from any `example_code_*.py` script

**Important**: When calling `get_acc_loss()`, pass the correct `dataset_name` argument (e.g., 'mnist', 'CIFAR10', 'CIFAR100') to ensure proper data preprocessing.

**Method naming conventions**: Use `train_MethodName` for the main function. If implementing multiple variants (e.g., with different optimizers), add suffixes like `_SGD` or separate functions within the same file. See `utils_methods_FedCVC.py` or `utils_methods_A_FedPD.py` for examples.

**Note**: Avoid duplicate entries in `__all__` list (the current `Methods/__init__.py` has duplicates for `train_FedCVC` and `train_FedCVC_SGD`).

## Directory Structure Notes

- `Folder/Data/` - Processed data partitions (auto-generated from DatasetObject)
  - Contains `clnt_x.npy`, `clnt_y.npy` (client data), `tst_x.npy`, `tst_y.npy` (test data)
- `Folder/Data/Raw/` - Downloaded datasets
- `Folder/Model/` - Saved model checkpoints and performance metrics
  - `{model_name}_init_mdl.pt` - Shared initial model for fair comparison
  - Method-specific subdirectories with `cld_avg_{N}com.pt` (global models) and `{N}_com_tst_cur_cld_perf.npy` (performance)
  - `{N}_clnt_params_list.npy` - Client model parameters at round N
  - `{N}_hist_params_diffs.npy` - Historical parameter differences at round N
- `Folder/Runs_[MethodName]/` - TensorBoard logs organized by experiment name
  - Contains `events.out.tfevents.*` files and `Logs/` subdirectory with `{method}_last_100_rounds.txt`
- `Folder/Accuracy/` - Final results files (mean ± variance of last 100 rounds)
- `data_path` variable controls where outputs are stored (default: `'Folder/'`)

### File Format Details

**PyTorch model files (.pt):**
- Contains complete neural network weights
- Load with: `model = torch.load('path/to/model.pt')`
- Used for inference or continuing training

**NumPy arrays (.npy):**
- Contains numerical data (parameters, performance metrics)
- Load with: `data = np.load('path/to/file.npy')`
- Performance files have shape: `(n_rounds, 2)` where column 0 is loss, column 1 is accuracy

**Text results (.txt):**
- Human-readable statistics in format: `mean ± variance`
- Found in `Folder/Accuracy/` or `Folder/Runs_[Method]/.../Logs/`

See `OUTPUT_FILES_GUIDE.md` (written in Chinese) for detailed file format documentation with examples.

## Device Configuration

GPU is set via environment variable in `utils_general.py:14-15`. To change GPU, modify line 15:
```python
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # Change "0" to desired GPU ID
```

## Model-Dataset Mapping

Common model names (see `Model/utils_models.py` and `Model/model.py`):
- `mnist_2NN` - 2-layer NN for MNIST (28x28 grayscale, 10 classes)
- `emnist_NN` - 2-layer NN for EMNIST
- `femnist` - 2-layer NN for FEMNIST (62 classes)
- `cifar10_LeNet` - LeNet for CIFAR10 (32x32 RGB, 10 classes)
- `cifar100_LeNet` - LeNet for CIFAR100 (32x32 RGB, 100 classes)
- `Resnet18` - ResNet18 for CIFAR10 (with GroupNorm instead of BatchNorm)
- `Resnet18_100` - ResNet18 for CIFAR100
- `Resnet18_200` - ResNet18 for Tiny ImageNet (200 classes)
- `Tiny_ImageNet_ViT` or `ViT_Tiny` - Vision Transformer for Tiny ImageNet
- `fer2013_LeNet` - LeNet for facial expression recognition (7 classes)
- `sports` - EfficientNet-B0 for sports classification (100 classes)
- `shakes_LSTM` - LSTM for Shakespeare text (80 characters)
- `ViT_B32_65` - ViT-B/32 for OfficeHome (65 classes, requires 224x224 input)
- `ViT_B32_345` - ViT-B/32 for DomainNet (345 classes, requires 224x224 input)

**Note**: All ResNet18 and EfficientNet variants use GroupNorm instead of BatchNorm for better federated learning performance. This is automatically handled by the `replace_bn_with_gn()` function in `Model/utils_models.py:8-23`.

## Dataset-Specific Experiment Scripts

The codebase includes specialized example scripts for different datasets:
- `example_code_mnist.py` - MNIST with 2NN model
- `example_code_cifar10.py` - CIFAR-10 with LeNet/ResNet18
- `example_code_cifar100.py` - CIFAR-100 with LeNet/ResNet18
- `example_code_Tiny_ImageNet.py` - Tiny ImageNet with ResNet18/ViT
- `example_code_officehome.py` - Office Home domain adaptation
- `example_code_sports.py` / `example_code_sports_22.py` - Sports classification
- `example_code_mvtec_ad.py` - MVTC anomaly detection
- `example_femnist.py` - FEMNIST (LEAF dataset)
- `example_shakespeare.py` - Shakespeare text (LEAF dataset)

Each script demonstrates dataset-specific configurations including data distribution rules, model architectures, and hyperparameters appropriate for that dataset.

## Available FL Methods

Implemented in `Methods/` directory (19 method files, 24 exported functions):
- **Baselines**: FedAvg, FedProx, SCAFFOLD
- **Regularization-based**: FedDyn, FedVARP, FedGamma, FedDC, FedCVC (+ FedCVC_SGD)
- **SAM-based**: FedLESAM, FedLESAM_D, MoFedSAM, FedGloSS, FedGKD
- **Primal-Dual**: A_FedPD (+ A_FedPD_SGD), FedSpeed (+ FedSpeed_SGD), FedSMOO
- **Other**: FedDisco, FedCM, FedAdan, FedDA2, RFL_DFDC

Each method file may contain multiple algorithm variants (e.g., `train_FedLESAM` and `train_FedLESAM_D` in the same file).

**Note**: The following methods have dual variants (standard and SGD optimizer):
- `A_FedPD` / `A_FedPD_SGD`
- `FedCVC` / `FedCVC_SGD`
- `FedSpeed` / `FedSpeed_SGD`

Check `Methods/__init__.py` for the complete list of exported function names.

## Performance File Formats

The codebase supports multiple performance file naming conventions. When using `view_image.py`, the tool automatically searches for:
- `*_com_tst_cur_cld_perf.npy` - Standard format (e.g., `10_com_tst_cur_cld_perf.npy`)
- `*com_tst_perf_sel.npy` - FedAvg format
- `*_com_tst_perf.npy` - Alternative format
- `*perf*.npy` - Generic fallback

Performance data structure: `[round_index, [loss, accuracy]]`
- Use `perf[:, 0]` for loss values
- Use `perf[:, 1]` for accuracy values

## ViT Models for OfficeHome/DomainNet

OfficeHome and DomainNet use Vision Transformer (ViT-B/32) models instead of ResNet18. Key differences:

**Model requirements:**
- Input size: 224x224 (vs 64x64 for ResNet18)
- Parameters: ~87M (vs ~11M for ResNet18)
- Better for domain adaptation tasks

**Recommended hyperparameters for ViT:**
```python
learning_rate = 0.01  # Lower than 0.1 for ResNet
epoch = 10  # Increase from 5
com_amount = 800  # Increase from 400
batch_size = 32  # Decrease from 50 to save memory
```

**Important**: When switching between ResNet18 and ViT models, you must delete cached data and models:
```bash
# Delete old data cache
rm -rf Folder/Data/officehome_*
rm -rf Folder/Data/DomainNet_*
rm -rf Folder/Model/officehome_*
rm -rf Folder/Model/domainnet_*
```

## Checkpointing and Resume

All training functions support automatic checkpointing and resume:
- Models are saved every `save_period` rounds to `{data_path}Model/{data_obj.name}/{suffix}/{i}com_sel.pt`
- If training is interrupted, setting `trial=False` enables automatic resume from the last checkpoint
- The code detects existing checkpoints and continues from the last saved iteration
- Performance metrics are saved to `{i}_com_tst_cur_cld_perf.npy` for each checkpoint

**Typical workflow**:
```python
# First run: trial=True (default)
[avg_cld_mdls, tst_cur_cld_perf] = train_FedAvg(..., trial=True, ...)

# If interrupted, resume with trial=False
[avg_cld_mdls, tst_cur_cld_perf] = train_FedAvg(..., trial=False, ...)
```

## Data Distribution Rules

The `DatasetObject` supports multiple data partitioning strategies via the `rule` parameter:
- `'iid'` - Independent and identically distributed data across clients
- `'Dirichlet'` - Non-IID distribution using Dirichlet(alpha); lower alpha = more heterogeneous
- `'pathological'` - Each client gets data from at most N classes
- `unbalanced_sgm` - Controls data imbalance (0 = balanced, >0 = unbalanced)

The `data_obj.name` property encodes all partition settings: `{dataset}_{n_client}_{seed}_{rule}_{rule_arg}_{unbalanced_sgm}`

## Result Extraction and Analysis

**Standard practice**: Report mean ± variance of the last 100 rounds for fair comparison.

### Method 1: Automatic Stats Generation
```python
from utils_general import save_last_window_stats
# Methods automatically save to Folder/Runs_[Method]/[dataset]/Logs/{method}_last_100_rounds.txt
```

### Method 2: Manual Extraction
```python
# Extract last 100 rounds accuracy
start_round = max(0, com_amount - 100)
last_100_acc = [tst_cur_cld_perf[i][1] for i in range(start_round, com_amount)]
mean_acc = np.mean(last_100_acc)
var_acc = np.var(last_100_acc)

# Save to file
with open('Folder/Accuracy/results_YourMethod.txt', 'w') as f:
    f.write(f"{mean_acc} ± {var_acc}\n")
```

### Method 3: Load from Saved Performance Files
```python
perf = np.load('Folder/Model/[dataset]/[method]/[N]_com_tst_cur_cld_perf.npy')
# perf[:, 0] = loss values, perf[:, 1] = accuracy values
```

### Visualization

**Option 1: Using the view_image.py script**
```python
# Edit view_image.py and set:
METHOD_NAME = ['FedAvg', 'FedSpeed', 'FedDC']  # or single method as string
DATASET_NAME = 'mnist_500_20_Dirichlet_0.500'
# Then run: python view_image.py
```

**Option 2: Using utils_general.plot_method_metric()**
```python
from utils_general import plot_method_metric
plot_method_metric(['FedAvg', 'FedSpeed', 'FedDC'], 'acc', 'comparison.png')
```

The `view_image.py` tool provides:
- Smart path finding (avoids mismatching A_FedPD to A_FedPD_SGD)
- Support for multiple performance file formats
- Statistical output (final/best accuracy, improvements, variance)
- Side-by-side loss and accuracy plots
- Multi-method comparison plots

## Important Implementation Details

### UTF-8 Encoding on Windows
Several scripts (`main.py`, `view_image.py`) include UTF-8 wrapper code for stdout/stderr to handle Unicode output correctly on Windows. If creating new scripts that print Unicode, include:
```python
import sys
import io
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
```

### Data Preprocessing by Dataset
The `Dataset` class in `Data/utils_dataset.py:674-760` handles different datasets with specific preprocessing:
- **MNIST/EMNIST/SVHN/FEMNIST**: Direct tensor conversion
- **CIFAR10/100**: Random horizontal flip and random crop (padding=4) for training only
- **Tiny ImageNet/fer2013/celea**: Random horizontal flip and random crop (padding=8) for training only
- **Shakespeare**: Character-to-index conversion

### Client Sampling Strategy
Most methods use `act_prob` to sample clients each round:
- Actual participating clients = `round(n_client * act_prob)`
- For `n_client=500` and `act_prob=0.02`, approximately 10 clients participate per round
- Some methods (e.g., FedDisco) use distribution-based weighting instead of random sampling

### Aggregation Weights
The standard aggregation uses `weight_list` based on client data sizes:
```python
weight_list = [len(clnt_y[i]) / sum(len(clnt_y[j]) for j in selected_clients)
               for i in selected_clients]
```
Some methods (e.g., FedDisco) modify these weights based on distribution similarity.

### Custom Optimizers
The `optimizer/` directory contains specialized optimizers:
- **SAM variants**: SAM, ESAM, TSAM, DRegSAM, LESAM, LESAM_D, LESAM_S
- **GAM variants**: GAM, GAM_KL (for flat minima optimization)
- **Adan**: Adaptive momentum optimizer
- These are imported in specific method files (e.g., FedLESAM uses LESAM_D)

## Common Issues and Troubleshooting

### CUDA Out of Memory
- Reduce `batch_size` (typically from 50 to 25 or 10)
- Reduce `act_prob` to sample fewer clients per round
- Check GPU usage with `nvidia-smi` in terminal

### Data Loading Errors
- Ensure datasets are downloaded to `Folder/Data/Raw/`
- For EMNIST, manually download from [NIST](https://www.nist.gov/itl/products-and-services/emnist-dataset) and place in `Folder/Data/Raw/matlab/`
- For FEMNIST/Shakespeare, run LEAF preprocessing scripts first (see comments in `example_code_*.py`)

### Model Architecture Mismatches
- Always verify `model_name` matches the dataset (e.g., `cifar10_LeNet` for CIFAR10, not `mnist_2NN`)
- Check input shape requirements: MNIST uses 28x28 grayscale, CIFAR uses 32x32 RGB
- ResNet18 models expect specific input sizes; use LeNet for smaller images

### Hyperparameter Tuning Guidelines
- **Learning rate**: Start with 0.1, reduce if training is unstable
- **Alpha coef** (proximal term): 0.1 for most methods, increase for more regularization
- **Rho** (SAM radius): 0.1-0.2 for SAM-based methods
- **Beta** (auxiliary parameters): 0.1-0.3 depending on method
- **Epoch**: 5 for most experiments, increase for faster convergence
- **Client participation** (`act_prob`): 0.02 for 500 clients (~10 clients/round)

### Additional Utilities

**`fix_hist_loading.py`** - Script to add file existence checks when loading checkpoint history files. Use this if you encounter errors when resuming training with `trial=False`. It modifies methods to safely check if history files exist before loading them.

**`test_viewer.py`** - Testing utility for the visualization tool. Run this to verify that `view_image.py` can correctly locate and load performance files from your experiments.

**`test_vit_models.py`** - Test script for ViT-B/32 models used in OfficeHome and DomainNet datasets. Validates model creation and forward pass with expected input/output shapes.
