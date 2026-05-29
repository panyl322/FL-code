"""
快速诊断脚本 - 在训练OfficeHome的电脑上运行
"""
import numpy as np
import os

data_path = 'Folder/'
TEST_DOMAIN = 'Art'  # 修改为你的测试域

print("=" * 70)
print("OfficeHome 快速诊断")
print("=" * 70)

# 1. 检查性能文件
perf_dir = f'Folder/Model/officehome_LODO_{TEST_DOMAIN}_seed20/'
if os.path.exists(perf_dir):
    print(f"\n[1] 查找训练结果...")

    # 找所有方法
    for method_dir in os.listdir(perf_dir):
        if not os.path.isdir(os.path.join(perf_dir, method_dir)):
            continue

        method_path = os.path.join(perf_dir, method_dir)

        # 找性能文件
        perf_files = [f for f in os.listdir(method_path) if f.endswith('_com_tst_cur_cld_perf.npy')]

        if perf_files:
            for perf_file in perf_files:
                full_path = os.path.join(method_path, perf_file)
                try:
                    perf = np.load(full_path)

                    # 提取方法名
                    if 'FedAvg' in method_dir:
                        method_name = 'FedAvg'
                    elif 'FedProx' in method_dir:
                        method_name = 'FedProx'
                    elif 'FedDyn' in method_dir:
                        method_name = 'FedDyn'
                    else:
                        method_name = method_dir.split('_')[0]

                    print(f"\n  方法: {method_name}")
                    print(f"    路径: {method_dir}")
                    print(f"    文件: {perf_file}")
                    print(f"    轮次: {len(perf)}")
                    print(f"    第1轮: Loss={perf[0][0]:.4f}, Acc={perf[0][1]*100:.2f}%")
                    print(f"    最后轮: Loss={perf[-1][0]:.4f}, Acc={perf[-1][1]*100:.2f}%")

                    # 检查是否有进步
                    first_10_acc = perf[:min(10, len(perf)), 1].mean()
                    last_10_acc = perf[-min(10, len(perf)):, 1].mean()
                    print(f"    前10轮平均: {first_10_acc*100:.2f}%")
                    print(f"    后10轮平均: {last_10_acc*100:.2f}%")

                    if last_10_acc > first_10_acc + 0.05:
                        print(f"    [OK] 模型在学习中（准确率提升{((last_10_acc-first_10_acc)/first_10_acc*100):.1f}%）")
                    elif last_10_acc < 0.01:
                        print(f"    [问题] 准确率接近0%，模型可能未训练")
                    else:
                        print(f"    [警告] 准确率提升不明显")

                except Exception as e:
                    print(f"    [错误] 无法加载 {perf_file}: {e}")
else:
    print(f"\n[错误] 未找到模型目录: {perf_dir}")

# 2. 检查数据
print(f"\n[2] 检查数据...")
data_dir = f'{data_path}Data/officehome_LODO_{TEST_DOMAIN}_seed20'
if os.path.exists(data_dir):
    tst_x = np.load(f'{data_dir}/tst_x.npy', allow_pickle=True)
    tst_y = np.load(f'{data_dir}/tst_y.npy', allow_pickle=True)
    print(f"  测试集: {len(tst_x)} 样本")
    print(f"  图像尺寸: {tst_x.shape[1]}x{tst_x.shape[2]}x{tst_x.shape[3]}")
    print(f"  类别数: {len(np.unique(tst_y))}")

    # 检查训练数据
    if os.path.exists(f'{data_dir}/clnt_x.npy'):
        clnt_x = np.load(f'{data_dir}/clnt_x.npy', allow_pickle=True)
        clnt_y = np.load(f'{data_dir}/clnt_y.npy', allow_pickle=True)
        print(f"  客户端数: {len(clnt_x)}")
        total_train = sum(len(cx) for cx in clnt_x)
        print(f"  总训练样本: {total_train}")
        print(f"  测试/训练比: {len(tst_x)/total_train*100:.1f}%")

        for i, (cx, cy) in enumerate(zip(clnt_x, clnt_y)):
            print(f"    客户端{i}: {len(cx)} 样本, {len(np.unique(cy))} 类")
    else:
        print(f"  [警告] 未找到clnt_x.npy")
else:
    print(f"  [未找到] {data_dir}")

# 3. 建议
print(f"\n[3] 建议:")
print(f"  如果准确率<10%:")
print(f"    1. 降低学习率: learning_rate = 0.01 或 0.001")
print(f"    2. 增加训练轮次: epoch = 10, com_amount = 800")
print(f"    3. 检查训练日志，确认loss在下降")
print(f"  如果准确率10-30%:")
print(f"    1. 可能是域偏移问题，属于正常范围")
print(f"    2. 尝试更多的数据增强")
print(f"    3. 尝试使用预训练模型")

print("\n" + "=" * 70)
