"""
对比OfficeHome和DomainNet的数据集特征
找出为什么相同配置下准确率差异巨大
"""
import os
import numpy as np

data_path = 'Folder/'

print("=" * 80)
print("OfficeHome vs DomainNet 数据集对比分析")
print("=" * 80)

# ========== OfficeHome ==========
print("\n【OfficeHome 数据集】")
officehome_dir = f'{data_path}Data/officehome_LODO_Art_seed20'
if os.path.exists(officehome_dir):
    tst_x = np.load(f'{officehome_dir}/tst_x.npy', allow_pickle=True)
    tst_y = np.load(f'{officehome_dir}/tst_y.npy', allow_pickle=True)
    print(f"测试集样本数: {len(tst_x):,}")
    print(f"图像尺寸: {tst_x.shape[1]}x{tst_x.shape[2]}x{tst_x.shape[3]}")
    print(f"类别数: {len(np.unique(tst_y))}")
    print(f"标签范围: [{tst_y.min()}, {tst_y.max()}]")
    print(f"像素值范围: [{tst_x.min():.3f}, {tst_x.max():.3f}]")

    # 类别分布
    unique, counts = np.unique(tst_y, return_counts=True)
    print(f"\n类别样本分布:")
    print(f"  每类最少: {counts.min()} 样本")
    print(f"  每类最多: {counts.max()} 样本")
    print(f"  每类平均: {counts.mean():.1f} 样本")
    print(f"  总测试样本: {counts.sum():,}")
else:
    print(f"  [未找到] {officehome_dir}")
    print(f"  请先运行 example_code_officehome.py 生成数据")

# ========== DomainNet ==========
print("\n【DomainNet 数据集】")
domainnet_dir = f'{data_path}Data/DomainNet_cached'
if os.path.exists(f'{domainnet_dir}/metadata.txt'):
    with open(f'{domainnet_dir}/metadata.txt', 'r') as f:
        metadata = eval(f.read())

    print(f"域数量: {len(metadata['domains'])}")
    print(f"类别数: {len(metadata['class_names'])}")

    # 加载一个测试域作为样本
    test_domain = 'clipart'
    if os.path.exists(f'{domainnet_dir}/{test_domain}_x.npy'):
        tst_x = np.load(f'{domainnet_dir}/{test_domain}_x.npy', allow_pickle=True)
        tst_y = np.load(f'{domainnet_dir}/{test_domain}_y.npy', allow_pickle=True)
        print(f"\n测试域 '{test_domain}':")
        print(f"  样本数: {len(tst_x):,}")
        print(f"  图像尺寸: {tst_x.shape[1]}x{tst_x.shape[2]}x{tst_x.shape[3]}")
        print(f"  标签范围: [{tst_y.min()}, {tst_y.max()}]")

        # 类别分布
        unique, counts = np.unique(tst_y, return_counts=True)
        print(f"\n  类别样本分布:")
        print(f"    每类最少: {counts.min()} 样本")
        print(f"    每类最多: {counts.max()} 样本")
        print(f"    每类平均: {counts.mean():.1f} 样本")
        print(f"    总测试样本: {counts.sum():,}")

    # 统计所有域的总样本数
    total_samples = 0
    for domain in metadata['domains']:
        if os.path.exists(f'{domainnet_dir}/{domain}_x.npy'):
            domain_x = np.load(f'{domainnet_dir}/{domain}_x.npy', allow_pickle=True)
            total_samples += len(domain_x)
    print(f"\n所有域总样本数: {total_samples:,}")
else:
    print(f"  [未找到] {domainnet_dir}/metadata.txt")
    print(f"  请先运行 example_code_domainnet.py 生成数据")

# ========== 对比分析 ==========
print("\n" + "=" * 80)
print("【关键差异分析】")
print("=" * 80)

print("""
可能的原因：

1. 【样本数量差异】
   - DomainNet: 每个域可能有几万到十几万样本
   - OfficeHome: 每个域约2000-4000样本
   → 样本少会导致模型训练不充分

2. 【类别数差异】
   - DomainNet: 345类，随机猜测0.3%
   - OfficeHome: 65类，随机猜测1.5%
   → 但这不应该导致准确率差异这么大

3. 【域偏移程度】
   - OfficeHome的4个域（Art, Clipart, Product, Real World）风格差异可能很大
   - 例如: Art域是艺术画作，Real World是真实照片
   → 跨域泛化可能更困难

4. 【训练/测试域分布】
   检查一下训练域的样本数量和分布是否合理

5. 【学习率问题】
   - OfficeHome可能需要更小的学习率
   - 或更多的训练轮次
""")

# 检查OfficeHome训练数据
if os.path.exists(officehome_dir):
    print("\n检查OfficeHome训练数据分布...")
    # 检查是否有clnt_x和clnt_y
    if os.path.exists(f'{officehome_dir}/clnt_x.npy'):
        clnt_x = np.load(f'{officehome_dir}/clnt_x.npy', allow_pickle=True)
        clnt_y = np.load(f'{officehome_dir}/clnt_y.npy', allow_pickle=True)
        print(f"  客户端数量: {len(clnt_x)}")
        total_train = sum(len(cx) for cx in clnt_x)
        print(f"  总训练样本: {total_train:,}")
        for i, (cx, cy) in enumerate(zip(clnt_x, clnt_y)):
            print(f"    客户端{i}: {len(cx):5d} 样本, {len(np.unique(cy))} 类")
    else:
        print(f"  [警告] 未找到clnt_x.npy，数据可能未正确分配到客户端")

print("\n" + "=" * 80)
print("【建议】")
print("=" * 80)

print("""
如果OfficeHome准确率只有7%：

1. 检查训练日志，看loss是否在下降
   - 如果loss不下降：学习率可能太大，尝试0.01或0.001
   - 如果loss下降但准确率低：可能是过拟合或域偏移

2. 增加训练轮次
   - epoch: 5 → 10
   - com_amount: 400 → 800

3. 调整学习率
   - learning_rate: 0.1 → 0.01 或 0.001
   - ViT通常需要更小的学习率

4. 检查模型是否正确训练
   - 查看训练集准确率（如果训练集也很低，说明模型没学好）
   - 查看测试集准确率（如果训练集高测试集低，说明过拟合/域偏移）

5. 尝试数据增强
   - OfficeHome可能需要更强的数据增强

6. 对比训练配置
   - 确保OfficeHome和DomainNet使用相同的超参数设置
""")
