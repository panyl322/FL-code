"""
联邦学习训练曲线可视化工具

用法:
    python view_image.py

功能:
    1. 显示指定FL算法的训练曲线（准确率和损失）
    2. 输出最终性能指标
    3. 支持通过修改参数查看不同算法
"""

import sys
import io

# 设置标准输出编码为UTF-8，修复Windows下的Unicode显示问题
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import numpy as np
import matplotlib.pyplot as plt
import os
import glob
from pathlib import Path
from datetime import datetime

# ==================== 配置参数 ====================

# 修改这里的参数来查看不同算法的结果
# 可用的方法包括: FedAvg, FedDC, FedProx, Scaffold, FedSpeed, FedSMOO, FedCM,
#                A_FedPD, A_FedPD_SGD, FedLESAM_D, FedDyn, FedDisco, FedCVC,
#                MoFedSAM, FedGloss, RFL_DFDC, FedGamma
# METHOD_NAME = ['FedAvg','Scaffold','A_FedPD','A_FedPD_SGD','FedCVC','FedCVC_SGD','FedDyn','FedDyn_CP','FedDC','FedDC_CP','FedSpeed','FedSpeed_CP','FedSMOO-CP','FedSMOO','FedGLOSS','FedGLOSS_CP','FedLESAM_D','FedLESAM_D_CP',"FedPM","FedKPM_C","FedAPC","FedKPM","FedCBD"]  # 算法名称（注意是 A_FedPD_SGD，不是 A_FedPA_SGD）
METHOD_NAME = ['FedAvg',"Scaffold","FedPM","FedAPC"]  # 算法名称（注意是 A_FedPD_SGD，不是 A_FedPA_SGD）
DATASET_NAME = 'CIFAR100_100_20_Dirichlet_0.100'  # 数据集名称（已检测到的数据集）
DATA_PATH = 'Folder/'  # 数据路径（修改为正确的路径）

# 可选：指定具体的实验路径（如果上述参数不匹配）
# CUSTOM_MODEL_PATH = ''  # 留空则自动查找
CUSTOM_MODEL_PATH = ''

# 提示：可用的数据集包括：
# - 增加轮数50 (500个客户端)
# - mnist_50_20_Dirichlet_0.600 (50个客户端)
# - mnist_5_20_Dirichlet_0.600 (5个客户端)

# ==================== 工具函数 ====================

def find_model_path(method_name, dataset_name, data_path):
    """
    自动查找指定方法的模型路径
    智能匹配：优先选择最精确的匹配，避免 A_FedPD 匹配到 A_FedPD_SGD
    """
    import re
    base_path = os.path.join(data_path, 'Model', dataset_name)

    if not os.path.exists(base_path):
        print(f"⚠️  数据集目录不存在: {base_path}")
        return None

    all_dirs = sorted(os.listdir(base_path))

    # 精确匹配策略：
    # 1. 完全匹配方法名后跟下划线（A_FedPD_）
    # 2. 避免匹配到更长的方法名（如 A_FedPD 不应该匹配 A_FedPD_SGD）

    def match_score(dirname):
        """计算目录名与方法名的匹配分数"""
        if not dirname.startswith(method_name):
            return 0

        # 获取方法名后的部分
        remaining = dirname[len(method_name):]

        # 完全匹配：目录名以 method_name_ 开头
        if remaining.startswith('_'):
            # 检查后面是否跟着另一个完整的方法名（避免 A_FedPD 匹配到 A_FedPD_SGD）
            # 如果剩余部分的下一个"词"是已知的方法变体，降低分数
            next_part = remaining[1:].split('_')[0] if len(remaining) > 1 else ''
            # 如果后面跟着 "SGD" 等变体标识，说明这是一个更具体的方法，不应该被短名称匹配
            if next_part in ['SGD', 'Adam', 'RMSprop']:
                return 1  # 低分数，表示这是更具体方法的匹配
            return 100  # 高分数，精确匹配

        # 部分匹配（包含方法名但不以前缀开头）
        if method_name in dirname:
            return 50

        return 0

    # 计算所有目录的匹配分数
    scored_dirs = [(d, match_score(d)) for d in all_dirs]
    matching_dirs = [(d, score) for d, score in scored_dirs if score > 0]

    if not matching_dirs:
        print(f"⚠️  未找到 {method_name} 的模型目录")
        print(f"   搜索路径: {base_path}")
        print(f"\n可用的目录:")
        for d in all_dirs[:10]:  # 只显示前10个
            print(f"  - {d}")
        if len(all_dirs) > 10:
            print(f"  ... 还有 {len(all_dirs) - 10} 个目录")
        return None

    # 按分数排序，分数相同则按修改时间排序
    matching_dirs.sort(key=lambda x: (x[1], os.path.getmtime(os.path.join(base_path, x[0]))), reverse=True)

    # 只取最高分数的匹配项
    max_score = matching_dirs[0][1]
    best_matches = [d for d, score in matching_dirs if score == max_score]

    if len(best_matches) > 1:
        print(f"⚠️  找到多个 {method_name} 的目录（分数{max_score}），选择最新的:")
        for d in best_matches:
            full_path = os.path.join(base_path, d)
            mtime = os.path.getmtime(full_path)
            print(f"  - {d}")
        best_matches.sort(key=lambda d: os.path.getmtime(os.path.join(base_path, d)), reverse=True)

    selected_path = os.path.join(base_path, best_matches[0])
    print(f"✓ 找到模型路径: {selected_path}")
    return selected_path


def load_performance_data(model_path):
    """
    加载性能数据 - 支持多种文件命名格式
    """
    # 支持多种性能文件命名格式
    possible_patterns = [
        '*_com_tst_cur_cld_perf.npy',    # 格式1: 10_com_tst_cur_cld_perf.npy
        '*com_tst_perf_sel.npy',          # 格式2: 10com_tst_perf_sel.npy
        '*_com_tst_perf.npy',             # 格式3: 10_com_tst_perf.npy
        '*perf*.npy',                     # 格式4: 任何包含perf的npy文件
    ]

    perf_file = None
    for pattern in possible_patterns:
        perf_files = glob.glob(os.path.join(model_path, pattern))
        if perf_files:
            # 使用最后一个通信轮次的文件
            perf_file = sorted(perf_files)[-1]
            print(f"✓ 找到性能文件: {os.path.basename(perf_file)}")
            break

    if not perf_file:
        print(f"❌ 未找到性能文件")
        print(f"   搜索的路径: {model_path}")
        print(f"   搜索的格式:")
        for pattern in possible_patterns:
            print(f"     - {pattern}")
        print(f"\n   实际文件列表:")
        if os.path.exists(model_path):
            for f in os.listdir(model_path):
                print(f"     - {f}")
        return None

    try:
        perf_data = np.load(perf_file)
        print(f"✓ 数据加载成功，形状: {perf_data.shape}")
        return perf_data
    except Exception as e:
        print(f"❌ 加载数据失败: {e}")
        return None


def load_all_performance_data(model_base_path, method_name):
    """
    从所有匹配的目录中收集性能数据
    这个函数会查找所有包含method_name的目录，并尝试从中提取性能数据
    """
    import re

    parent_dir = os.path.dirname(model_base_path)
    all_perf_data = []

    # 查找所有相关的目录
    dirs = []
    for item in os.listdir(parent_dir):
        item_path = os.path.join(parent_dir, item)
        if os.path.isdir(item_path) and method_name.lower() in item.lower():
            dirs.append(item_path)

    if not dirs:
        print(f"❌ 未找到包含 {method_name} 的目录")
        return None

    print(f"✓ 找到 {len(dirs)} 个相关目录")

    # 从每个目录中提取性能数据
    for dir_path in sorted(dirs):
        # 尝试多种文件格式
        perf_file = None
        for pattern in ['*com_tst_perf_sel.npy', '*_com_tst_cur_cld_perf.npy', '*_com_tst_perf.npy', '*perf*.npy']:
            files = glob.glob(os.path.join(dir_path, pattern))
            if files:
                perf_file = sorted(files)[-1]
                break

        if perf_file:
            try:
                data = np.load(perf_file)
                all_perf_data.append(data)
                print(f"  ✓ 从 {os.path.basename(dir_path)} 加载数据: {data.shape}")
            except Exception as e:
                print(f"  ✗ 加载 {os.path.basename(perf_file)} 失败: {e}")

    if all_perf_data:
        # 合并所有数据
        combined_data = np.concatenate(all_perf_data, axis=0)
        print(f"✓ 合并后数据形状: {combined_data.shape}")
        return combined_data

    return None


def load_round_by_round_data(model_path, com_amount):
    """
    逐轮加载性能数据（更详细）
    """
    all_rounds = []

    for round_num in range(1, com_amount + 1):
        # 尝试多种文件格式
        possible_names = [
            f'{round_num}_com_tst_cur_cld_perf.npy',
            f'{round_num}com_tst_perf_sel.npy',
            f'{round_num}_com_tst_perf.npy',
        ]

        loaded = False
        for fname in possible_names:
            perf_file = os.path.join(model_path, fname)
            if os.path.exists(perf_file):
                try:
                    round_data = np.load(perf_file)
                    all_rounds.append(round_data)
                    loaded = True
                    break
                except:
                    pass

        # if not loaded:
        #     print(f"  轮次 {round_num}: 未找到文件")

    if all_rounds:
        # 合并所有轮次的数据
        return np.concatenate(all_rounds, axis=0)

    return None


def plot_training_curves(perf_data, method_name, save_path=None):
    """
    绘制训练曲线（旧版，保持兼容性）
    """
    rounds = np.arange(1, len(perf_data) + 1)
    losses = perf_data[:, 0]
    accuracies = perf_data[:, 1] * 100  # 转换为百分比

    # 创建图表
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 子图1: 损失曲线
    axes[0].plot(rounds, losses, 'b-', linewidth=2, marker='o', markersize=4, label='Train Loss')
    axes[0].set_xlabel('Communication Round', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Loss', fontsize=12, fontweight='bold')
    axes[0].set_title(f'{method_name} - Training Loss', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3, linestyle='--')
    axes[0].legend(loc='upper right', fontsize=10)

    # 添加最终值标注
    final_loss = losses[-1]
    axes[0].annotate(f'Final: {final_loss:.4f}',
                     xy=(rounds[-1], final_loss),
                     xytext=(rounds[-1]*0.7, final_loss*1.2),
                     fontsize=10,
                     bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.3),
                     arrowprops=dict(arrowstyle='->', color='red'))

    # 子图2: 准确率曲线
    axes[1].plot(rounds, accuracies, 'g-', linewidth=2, marker='s', markersize=4, label='Test Accuracy')
    axes[1].set_xlabel('Communication Round', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    axes[1].set_title(f'{method_name} - Test Accuracy', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3, linestyle='--')
    axes[1].legend(loc='lower right', fontsize=10)

    # 添加最终值标注
    final_acc = accuracies[-1]
    axes[1].annotate(f'Final: {final_acc:.2f}%',
                     xy=(rounds[-1], final_acc),
                     xytext=(rounds[-1]*0.7, final_acc*0.95),
                     fontsize=10,
                     bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgreen', alpha=0.3),
                     arrowprops=dict(arrowstyle='->', color='red'))

    plt.tight_layout()

    # 保存图表
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ 图表已保存到: {save_path}")

    plt.show()


def plot_four_comprehensive_charts(perf_data, method_name, save_path=None):
    """
    绘制4个综合图表：轮次-损失、轮次-准确率、通信量-准确率、时间-轮次

    Args:
        perf_data: 性能数据，形状为 (n_rounds, 4) 或 (n_rounds, 2)
                   新格式: [loss, accuracy, communication_cost, elapsed_time]
                   旧格式: [loss, accuracy]
        method_name: 方法名称
        save_path: 保存路径
    """
    # 检查数据格式
    has_comm_time = perf_data.shape[1] >= 4

    rounds = np.arange(1, len(perf_data) + 1)
    losses = perf_data[:, 0]
    accuracies = perf_data[:, 1] * 100  # 转换为百分比

    # 创建2x2子图
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # ==================== 子图1: 轮次-损失 ====================
    axes[0, 0].plot(rounds, losses, 'b-', linewidth=2, marker='o', markersize=3, label='Training Loss')
    axes[0, 0].set_xlabel('Communication Round', fontsize=11, fontweight='bold')
    axes[0, 0].set_ylabel('Loss', fontsize=11, fontweight='bold')
    axes[0, 0].set_title(f'{method_name} - Training Loss vs Round', fontsize=12, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3, linestyle='--')
    axes[0, 0].legend(loc='upper right', fontsize=9)

    # 标注最终损失
    final_loss = losses[-1]
    axes[0, 0].text(0.98, 0.95, f'Final: {final_loss:.4f}',
                    transform=axes[0, 0].transAxes, ha='right', va='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                    fontsize=9)

    # ==================== 子图2: 轮次-准确率 ====================
    axes[0, 1].plot(rounds, accuracies, 'g-', linewidth=2, marker='s', markersize=3, label='Test Accuracy')
    axes[0, 1].set_xlabel('Communication Round', fontsize=11, fontweight='bold')
    axes[0, 1].set_ylabel('Accuracy (%)', fontsize=11, fontweight='bold')
    axes[0, 1].set_title(f'{method_name} - Test Accuracy vs Round', fontsize=12, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3, linestyle='--')
    axes[0, 1].legend(loc='lower right', fontsize=9)

    # 标注最终准确率
    final_acc = accuracies[-1]
    best_acc = accuracies.max()
    best_round = np.argmax(accuracies) + 1
    axes[0, 1].text(0.98, 0.95, f'Final: {final_acc:.2f}%\nBest: {best_acc:.2f}% (R{best_round})',
                    transform=axes[0, 1].transAxes, ha='right', va='top',
                    bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5),
                    fontsize=9)

    # ==================== 子图3: 通信量-准确率 ====================
    if has_comm_time:
        # 直接使用保存的次数值，单位为"倍模型大小"
        comm_costs_x = perf_data[:, 2]

        axes[1, 0].plot(comm_costs_x, accuracies, 'purple', linewidth=2, marker='^', markersize=3, label='Accuracy')
        axes[1, 0].set_xlabel('Communication Cost (× model size)', fontsize=11, fontweight='bold')
        axes[1, 0].set_ylabel('Accuracy (%)', fontsize=11, fontweight='bold')
        axes[1, 0].set_title(f'{method_name} - Test Accuracy vs Communication Cost', fontsize=12, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3, linestyle='--')
        axes[1, 0].legend(loc='lower right', fontsize=9)

        # 标注关键点
        total_comm_x = comm_costs_x[-1]
        axes[1, 0].text(0.98, 0.05, f'Total Comm: {total_comm_x:.0f} × model',
                        transform=axes[1, 0].transAxes, ha='right', va='bottom',
                        bbox=dict(boxstyle='round', facecolor='plum', alpha=0.5),
                        fontsize=9, color='white')
    else:
        axes[1, 0].text(0.5, 0.5, 'Communication data not available',
                        transform=axes[1, 0].transAxes, ha='center', va='center',
                        fontsize=12, style='italic', color='gray')
        axes[1, 0].set_xticks([])
        axes[1, 0].set_yticks([])

    # ==================== 子图4: 时间-准确率 ====================
    if has_comm_time:
        elapsed_times_min = perf_data[:, 3] / 60  # 转换为分钟
        axes[1, 1].plot(elapsed_times_min, accuracies, 'orange', linewidth=2, marker='d', markersize=3, label='Test Accuracy')
        axes[1, 1].set_xlabel('Elapsed Time (minutes)', fontsize=11, fontweight='bold')
        axes[1, 1].set_ylabel('Accuracy (%)', fontsize=11, fontweight='bold')
        axes[1, 1].set_title(f'{method_name} - Test Accuracy vs Time', fontsize=12, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3, linestyle='--')
        axes[1, 1].legend(loc='lower right', fontsize=9)

        # 标注最终准确率和时间
        final_acc = accuracies[-1]
        total_time_min = elapsed_times_min[-1]
        axes[1, 1].text(0.98, 0.05, f'Final: {final_acc:.2f}% @ {total_time_min:.2f} min',
                        transform=axes[1, 1].transAxes, ha='right', va='bottom',
                        bbox=dict(boxstyle='round', facecolor='orange', alpha=0.5),
                        fontsize=9)

        # 标注最好准确率
        best_acc_idx = np.argmax(accuracies)
        best_acc = accuracies[best_acc_idx]
        best_time_min = elapsed_times_min[best_acc_idx]
        axes[1, 1].text(0.98, 0.15, f'Best: {best_acc:.2f}% @ {best_time_min:.2f} min',
                        transform=axes[1, 1].transAxes, ha='right', va='bottom',
                        bbox=dict(boxstyle='round', facecolor='moccasin', alpha=0.5),
                        fontsize=9)
    else:
        axes[1, 1].text(0.5, 0.5, 'Time data not available',
                        transform=axes[1, 1].transAxes, ha='center', va='center',
                        fontsize=12, style='italic', color='gray')
        axes[1, 1].set_xticks([])
        axes[1, 1].set_yticks([])

    plt.tight_layout()

    # 保存图表
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ 4图综合图表已保存到: {save_path}")

    plt.show()


def plot_single_metric(perf_data, method_name, metric='accuracy', save_path=None):
    """
    绘制单个指标的详细图表（替代方案）
    """
    rounds = np.arange(1, len(perf_data) + 1)

    if metric == 'accuracy':
        values = perf_data[:, 1] * 100
        ylabel = 'Accuracy (%)'
        title = f'{method_name} - Test Accuracy'
        color = 'green'
        marker = 's'
    else:  # loss
        values = perf_data[:, 0]
        ylabel = 'Loss'
        title = f'{method_name} - Training Loss'
        color = 'blue'
        marker = 'o'

    plt.figure(figsize=(10, 6))
    plt.plot(rounds, values, color=color, linewidth=2.5, marker=marker, markersize=5, label=metric.capitalize())
    plt.xlabel('Communication Round', fontsize=13, fontweight='bold')
    plt.ylabel(ylabel, fontsize=13, fontweight='bold')
    plt.title(title, fontsize=15, fontweight='bold')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.legend(loc='best', fontsize=11)

    # 添加数值标注
    for i, (x, y) in enumerate(zip(rounds, values)):
        if i % max(1, len(rounds)//10) == 0 or i == len(rounds)-1:  # 只标注部分点
            plt.annotate(f'{y:.3f}' if metric == 'loss' else f'{y:.1f}%',
                        (x, y),
                        textcoords="offset points",
                        xytext=(0, 10),
                        ha='center',
                        fontsize=8)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ 图表已保存到: {save_path}")

    plt.show()


def print_statistics(perf_data, method_name):
    """
    打印统计信息（支持新旧数据格式）
    """
    print("\n" + "="*60)
    print(f"📊 {method_name} - 训练结果统计")
    print("="*60)

    losses = perf_data[:, 0]
    accuracies = perf_data[:, 1] * 100

    # 检查是否有通信量和时间数据
    has_comm_time = perf_data.shape[1] >= 4

    # 最终结果
    final_round = len(perf_data)
    final_loss = losses[-1]
    final_acc = accuracies[-1]

    print(f"\n📈 最终性能 (第 {final_round} 轮):")
    print(f"  准确率: {final_acc:.2f}%")
    print(f"  损失:   {final_loss:.4f}")

    if has_comm_time:
        total_comm_x = perf_data[-1, 2]
        total_time_min = perf_data[-1, 3] / 60
        print(f"  总通信量: {total_comm_x:.0f} × model size")
        print(f"  总时间:   {total_time_min:.2f} 分钟")

    # 最好结果
    best_acc_idx = np.argmax(accuracies)
    best_acc = accuracies[best_acc_idx]
    best_round = best_acc_idx + 1

    print(f"\n🏆 最好准确率:")
    print(f"  准确率: {best_acc:.2f}% (第 {best_round} 轮)")

    if has_comm_time:
        best_comm_x = perf_data[best_acc_idx, 2]
        best_time_min = perf_data[best_acc_idx, 3] / 60
        print(f"  当时通信量: {best_comm_x:.0f} × model size")
        print(f"  当时时间:   {best_time_min:.2f} 分钟")

    # 统计信息
    print(f"\n📊 统计摘要:")
    print(f"  准确率范围: {accuracies.min():.2f}% - {accuracies.max():.2f}%")
    print(f"  准确率均值: {accuracies.mean():.2f}%")
    print(f"  准确率标准差: {accuracies.std():.2f}%")
    print(f"  损失范围: {losses.min():.4f} - {losses.max():.4f}")
    print(f"  损失均值: {losses.mean():.4f}")

    # 改进情况
    if len(perf_data) > 1:
        initial_acc = accuracies[0]
        improvement = final_acc - initial_acc
        improvement_pct = (improvement / initial_acc) * 100

        print(f"\n📈 改进情况:")
        print(f"  初始准确率: {initial_acc:.2f}%")
        print(f"  最终准确率: {final_acc:.2f}%")
        print(f"  绝对提升:   {improvement:+.2f}%")
        print(f"  相对提升:   {improvement_pct:+.1f}%")

    # 训练效率
    if has_comm_time and len(perf_data) > 1:
        total_comm_x = perf_data[-1, 2]
        total_time_min = perf_data[-1, 3] / 60

        # 计算达到某些准确率里程碑所需的通信量和时间
        milestones = [0.5, 0.6, 0.7, 0.8, 0.9]  # 50%, 60%, etc.
        print(f"\n⚡ 训练效率分析:")

        for milestone in milestones:
            target_acc = milestone * 100
            # 找到首次达到或超过此准确率的轮次
            reached_rounds = np.where(accuracies >= target_acc)[0]
            if len(reached_rounds) > 0:
                first_round = reached_rounds[0] + 1
                comm_at_x = perf_data[first_round - 1, 2]
                time_at_min = perf_data[first_round - 1, 3] / 60
                print(f"  达到 {target_acc:.0f}%: 第 {first_round} 轮, 通信量 {comm_at_x:.0f} × model, 时间 {time_at_min:.2f} min")
            else:
                print(f"  达到 {target_acc:.0f}%: 未达到")

        # 平均训练速度
        if total_time_min > 0:
            avg_rounds_per_min = len(perf_data) / total_time_min
            print(f"  平均速度: {avg_rounds_per_min:.2f} 轮/分钟")

    print("="*60 + "\n")


def compare_methods(method_names, dataset_name, data_path='Folder/'):
    """
    对比多个方法的性能
    """
    print("\n" + "="*70)
    print(f"📊 多方法对比分析")
    print("="*70)

    results = {}

    for method in method_names:
        model_path = find_model_path(method, dataset_name, data_path)
        if model_path:
            perf_data = load_performance_data(model_path)
            if perf_data is not None:
                results[method] = perf_data

    if not results:
        print("❌ 没有找到任何有效的数据")
        return

    # 检查是否有新格式数据
    has_new_data = any(perf.shape[1] >= 4 for perf in results.values())

    if has_new_data:
        # 使用新的4图对比模式
        print("✓ 检测到新格式数据，生成综合对比分析...")

        # 创建2x2子图布局
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        for method, perf_data in results.items():
            rounds = np.arange(1, len(perf_data) + 1)
            losses = perf_data[:, 0]
            accuracies = perf_data[:, 1] * 100

            # 子图1: 轮次-损失
            axes[0, 0].plot(rounds, losses, linewidth=2, marker='o', markersize=3, label=method)

            # 子图2: 轮次-准确率
            axes[0, 1].plot(rounds, accuracies, linewidth=2, marker='s', markersize=3, label=method)

            # 子图3: 通信量-准确率（如果有数据）
            if perf_data.shape[1] >= 4:
                # 直接使用保存的次数值，单位为"倍模型大小"
                comm_costs_x = perf_data[:, 2]
                axes[1, 0].plot(comm_costs_x, accuracies, linewidth=2, marker='^', markersize=3, label=method)

            # 子图4: 时间-准确率（如果有数据）
            if perf_data.shape[1] >= 4:
                elapsed_times_min = perf_data[:, 3] / 60
                axes[1, 1].plot(elapsed_times_min, accuracies, linewidth=2, marker='d', markersize=3, label=method)

        # 设置子图1: 轮次-损失
        axes[0, 0].set_xlabel('Communication Round', fontsize=11, fontweight='bold')
        axes[0, 0].set_ylabel('Loss', fontsize=11, fontweight='bold')
        axes[0, 0].set_title('Training Loss Comparison', fontsize=12, fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3, linestyle='--')
        axes[0, 0].legend(fontsize=8)

        # 设置子图2: 轮次-准确率
        axes[0, 1].set_xlabel('Communication Round', fontsize=11, fontweight='bold')
        axes[0, 1].set_ylabel('Accuracy (%)', fontsize=11, fontweight='bold')
        axes[0, 1].set_title('Test Accuracy Comparison', fontsize=12, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3, linestyle='--')
        axes[0, 1].legend(fontsize=8)

        # 设置子图3: 通信量-准确率
        axes[1, 0].set_xlabel('Communication Cost (× model size)', fontsize=11, fontweight='bold')
        axes[1, 0].set_ylabel('Accuracy (%)', fontsize=11, fontweight='bold')
        axes[1, 0].set_title('Accuracy vs Communication Cost', fontsize=12, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3, linestyle='--')
        axes[1, 0].legend(fontsize=8)

        # 设置子图4: 时间-准确率
        axes[1, 1].set_xlabel('Elapsed Time (minutes)', fontsize=11, fontweight='bold')
        axes[1, 1].set_ylabel('Accuracy (%)', fontsize=11, fontweight='bold')
        axes[1, 1].set_title('Test Accuracy vs Time', fontsize=12, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3, linestyle='--')
        axes[1, 1].legend(fontsize=8)

        plt.tight_layout()

        # 保存图表
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        comparison_path = f'image/method_comparison_4_charts_{timestamp}.png'
        plt.savefig(comparison_path, dpi=300, bbox_inches='tight')
        print(f"✓ 综合对比图表已保存到: {comparison_path}")
        plt.show()

    else:
        # 使用旧的双图对比模式
        print("✓ 使用旧格式数据，生成标准对比分析...")

        fig, axes = plt.subplots(1, 2, figsize=(15, 6))

        for method, perf_data in results.items():
            rounds = np.arange(1, len(perf_data) + 1)
            losses = perf_data[:, 0]
            accuracies = perf_data[:, 1] * 100

            axes[0].plot(rounds, losses, linewidth=2, marker='o', markersize=4, label=method)
            axes[1].plot(rounds, accuracies, linewidth=2, marker='s', markersize=4, label=method)

        axes[0].set_xlabel('Communication Round', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Loss', fontsize=12, fontweight='bold')
        axes[0].set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
        axes[0].grid(True, alpha=0.3, linestyle='--')
        axes[0].legend()

        axes[1].set_xlabel('Communication Round', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
        axes[1].set_title('Test Accuracy Comparison', fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3, linestyle='--')
        axes[1].legend()

        plt.tight_layout()

        # 保存图表
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        comparison_path = f'image/method_comparison_{timestamp}.png'
        plt.savefig(comparison_path, dpi=300, bbox_inches='tight')
        print(f"✓ 对比图表已保存到: {comparison_path}")
        plt.show()

    # 打印对比表格
    if has_new_data:
        print(f"\n{'Method':<20} {'Final Acc (%)':<15} {'Final Loss':<15} {'Best Acc (%)':<15} {'Total Comm (×model)':<15} {'Total Time (min)':<15}")
        print("-" * 95)
    else:
        print(f"\n{'Method':<20} {'Final Acc (%)':<15} {'Final Loss':<15} {'Best Acc (%)':<15}")
        print("-" * 65)

    for method, perf_data in results.items():
        final_acc = perf_data[-1, 1] * 100
        final_loss = perf_data[-1, 0]
        best_acc = (perf_data[:, 1] * 100).max()

        if perf_data.shape[1] >= 4:
            # 直接使用保存的次数值，单位为"倍模型大小"
            total_comm_x = perf_data[-1, 2]  # 传输了多少次模型大小
            total_time_min = perf_data[-1, 3] / 60

            print(f"{method:<20} {final_acc:<15.2f} {final_loss:<15.4f} {best_acc:<15.2f} {total_comm_x:<15.0f} {total_time_min:<15.2f}")
        else:
            print(f"{method:<20} {final_acc:<15.2f} {final_loss:<15.4f} {best_acc:<15.2f}")

    print("="*70 + "\n")


# ==================== 主函数 ====================

def main():
    print("\n" + "="*70)
    print("🤖 联邦学习训练曲线可视化工具")
    print("="*70 + "\n")

    # 如果METHOD_NAME是列表，直接进行多方法对比
    if isinstance(METHOD_NAME, list):
        print(f"📊 检测到多个方法 ({len(METHOD_NAME)}个)，进行对比分析...")
        print(f"   方法列表: {', '.join(METHOD_NAME)}")
        compare_methods(METHOD_NAME, DATASET_NAME, DATA_PATH)
        return

    # 查找模型路径（单个方法）
    if CUSTOM_MODEL_PATH:
        model_path = CUSTOM_MODEL_PATH
        print(f"使用自定义路径: {model_path}")
    else:
        model_path = find_model_path(METHOD_NAME, DATASET_NAME, DATA_PATH)

    if not model_path:
        print("\n❌ 无法找到模型数据，请检查配置参数")
        print("💡 提示: 修改脚本顶部的 METHOD_NAME 或 DATASET_NAME")
        return

    # 加载性能数据
    perf_data = load_performance_data(model_path)

    # 如果单文件加载失败或数据太少，尝试从多个目录收集
    if perf_data is None or len(perf_data) < 2:
        print("\n⚠️  单个文件数据不足，尝试从所有相关目录收集...")
        parent_dir = os.path.dirname(model_path)
        perf_data = load_all_performance_data(parent_dir, METHOD_NAME)

    if perf_data is None:
        print("\n❌ 无法加载数据")
        return

    print(f"✓ 数据加载成功，共 {len(perf_data)} 轮通信")

    # 打印统计信息
    print_statistics(perf_data, METHOD_NAME)

    # 绘制训练曲线
    print("\n📈 正在生成训练曲线...")

    # 生成带时间戳的文件名
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 检查数据格式并选择绘图方式
    if perf_data.shape[1] >= 4:
        print("✓ 检测到新格式数据（包含通信量和时间），生成4图综合分析...")
        plot_four_comprehensive_charts(perf_data, METHOD_NAME,
                                       save_path=f'image/{METHOD_NAME}_4_charts_{timestamp}.png')
    else:
        print("✓ 使用旧格式数据，生成标准训练曲线...")
        plot_training_curves(perf_data, METHOD_NAME,
                            save_path=f'image/{METHOD_NAME}_training_curves_{timestamp}.png')

    print("\n✅ 完成!")


if __name__ == '__main__':
    main()
