# 程序生成的文件说明

## 目录结构概览

```
Folder/
├── Data/                    # 数据文件目录
├── Model/                   # 训练好的模型
├── Runs_*/                  # TensorBoard日志
└── Accuracy/                # 结果汇总
```

---

## 📁 Data/ 目录

**作用**: 存储数据集分区和客户端数据

### 文件说明:

| 文件名 | 格式 | 说明 |
|--------|------|------|
| `clnt_x.npy` | NumPy数组 | 客户端数据特征，形状: (n_client, n_samples, 784) |
| `clnt_y.npy` | NumPy数组 | 客户端数据标签，形状: (n_client, n_samples) |
| `tst_x.npy` | NumPy数组 | 测试集特征，形状: (10000, 784) |
| `tst_y.npy` | NumPy数组 | 测试集标签，形状: (10000,) |

### 示例路径:
```
Folder/Data/mnist_50_20_Dirichlet_0.600/
  ├── clnt_x.npy    # 每个客户端的MNIST图像数据
  ├── clnt_y.npy    # 每个客户端的数字标签(0-9)
  ├── tst_x.npy     # 测试集图像
  └── tst_y.npy     # 测试集标签
```

---

## 📁 Model/ 目录

**作用**: 存储训练过程中的模型参数和性能指标

### 文件说明:

| 文件名 | 格式 | 说明 |
|--------|------|------|
| `{model}_init_mdl.pt` | PyTorch模型 | 所有方法共享的初始模型权重 |
| `cld_avg_{N}com.pt` | PyTorch模型 | 第N轮通信后的全局模型 |
| `{N}_clnt_params_list.npy` | NumPy数组 | 第N轮所有客户端的模型参数 |
| `{N}_hist_params_diffs.npy` | NumPy数组 | 第N轮的历史参数差异 |
| `{N}_com_tst_cur_cld_perf.npy` | NumPy数组 | 第N轮的性能指标(损失,准确率) |

### 示例路径:
```
Folder/Model/mnist_50_20_Dirichlet_0.600/
  ├── mnist_2NN_init_mdl.pt                    # 初始模型
  └── FedSpeed_epoch5_alpha0_S10_.../          # FedSpeed方法的结果
      ├── cld_avg_1com.pt                       # 第1轮后的模型
      ├── cld_avg_2com.pt                       # 第2轮后的模型
      ├── ...
      ├── cld_avg_10com.pt                      # 第10轮后的模型
      ├── 10_clnt_params_list.npy               # 客户端参数
      ├── 10_hist_params_diffs.npy              # 参数差异
      └── 10_com_tst_cur_cld_perf.npy          # 性能指标
```

---

## 📁 Runs_*/ 目录

**作用**: TensorBoard日志文件，用于可视化训练过程

### 文件说明:

| 文件名 | 格式 | 说明 |
|--------|------|------|
| `events.out.tfevents.*` | TensorBoard事件文件 | 训练过程的所有指标 |
| `Logs/` | 目录 | 统计结果 |
| `{method}_last_100_rounds.txt` | 文本文件 | 最后100轮的平均性能 |

### 示例路径:
```
Folder/Runs_FedSpeed/mnist_50_20_Dirichlet_0.600/FedSpeed_epoch5_.../
  ├── events.out.tfevents.1234.5678           # TensorBoard日志
  └── Logs/
      └── FedSpeed_last_100_rounds.txt        # 统计结果
          内容示例:
          Method: FedSpeed
          Window: 100
          Loss
            0.35 ± 0.02
          Accuracy (%)
            89.52 ± 0.15
```

### 如何使用TensorBoard:
```bash
# 启动TensorBoard
tensorboard --logdir=./Folder/Runs_FedSpeed

# 在浏览器中打开
# http://localhost:6006
```

---

## 📁 Accuracy/ 目录

**作用**: 存储各方法的最终结果汇总

### 文件说明:

| 文件名 | 格式 | 说明 |
|--------|------|------|
| `results_FedFC.txt` | 文本 | FedCVC方法的最终准确率 |
| `results_*.txt` | 文本 | 其他方法的结果 |

### 示例内容:
```
0.8952 ± 0.0015
```
格式: `平均准确率 ± 方差`

---

## 文件格式详细说明

### 📄 .pt 文件 (PyTorch模型)
- **内容**: 完整的神经网络模型权重
- **加载方式**:
  ```python
  import torch
  model = torch.load('path/to/model.pt')
  ```
- **用途**: 模型推理、继续训练

### 📄 .npy 文件 (NumPy数组)
- **内容**: 数值数据（参数、性能指标等）
- **加载方式**:
  ```python
  import numpy as np
  data = np.load('path/to/file.npy')
  ```
- **用途**: 数据分析、结果可视化

### 📄 events.out.tfevents.* 文件
- **内容**: 训练过程的所有指标（损失、准确率、梯度等）
- **查看方式**: TensorBoard
- **用途**: 训练过程可视化、调试

### 📄 .txt 文件
- **内容**: 人类可读的统计结果
- **查看方式**: 文本编辑器
- **用途**: 快速查看最终结果

---

## 如何使用生成的文件

### 1. 查看训练曲线
```bash
tensorboard --logdir=./Folder/Runs_FedSpeed
```

### 2. 加载最佳模型
```python
import torch
model = torch.load('Folder/Model/.../cld_avg_10com.pt')
model.eval()
# 进行推理...
```

### 3. 分析性能数据
```python
import numpy as np
import matplotlib.pyplot as plt

# 加载性能数据
perf = np.load('Folder/Model/.../10_com_tst_cur_cld_perf.npy')

# perf[:, 0] 是损失值
# perf[:, 1] 是准确率

# 绘制准确率曲线
plt.plot(perf[:, 1])
plt.xlabel('Communication Round')
plt.ylabel('Test Accuracy')
plt.title('FedSpeed Performance')
plt.show()
```

### 4. 对比不同方法
```python
import os
import numpy as np

methods = ['FedSpeed', 'FedDC', 'FedAvg']
results = {}

for method in methods:
    file_path = f'Folder/Runs_{method}/.../performance.npy'
    if os.path.exists(file_path):
        results[method] = np.load(file_path)

# 绘制对比图
for method, data in results.items():
    plt.plot(data[:, 1], label=method)
plt.legend()
plt.show()
```

---

## 文件大小估算

以 MNIST 数据集，50个客户端，10轮通信为例:

| 目录/文件 | 大小 |
|-----------|------|
| Data/ (clnt_x, clnt_y, tst_x, tst_y) | ~150 MB |
| Model/ (每个方法的模型和参数) | ~50 MB per method |
| Runs_/ (TensorBoard日志) | ~10 MB per method |
| **总计** | ~1-2 GB (取决于运行的方法数量) |

---

## 清理旧文件

如果需要重新运行实验，可以删除 `Folder/` 目录:

```bash
# Windows
rmdir /s Folder

# Linux/Mac
rm -rf Folder
```

程序会自动重新创建所需目录。
