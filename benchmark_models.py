"""
ResNet18 vs ViT-B/32 性能对比测试
测试参数量、计算量、推理速度和显存占用
"""
import torch
import time
import numpy as np
from Model.utils_models import client_model

print("=" * 80)
print("ResNet18 vs ViT-B/32 性能对比")
print("=" * 80)

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"\n设备: {device}")

# 图像尺寸
batch_size = 32
img_size_64 = 64
img_size_224 = 224

results = []

# ========== 测试 ResNet18_65 ==========
print("\n" + "=" * 80)
print("【ResNet18_65】")
print("=" * 80)

model_resnet = client_model('Resnet18_65')
model_resnet = model_resnet.to(device)
model_resnet.eval()

# 参数量
n_params = sum(p.numel() for p in model_resnet.parameters())
n_trainable = sum(p.numel() for p in model_resnet.parameters() if p.requires_grad)
print(f"参数量: {n_params:,} ({n_params * 4 / 1024 / 1024:.2f} MB)")

# 测试不同图像尺寸
for img_size in [64, 224]:
    print(f"\n图像尺寸: {img_size}x{img_size}")

    x = torch.randn(batch_size, 3, img_size, img_size).to(device)

    # 预热
    with torch.no_grad():
        for _ in range(10):
            _ = model_resnet(x)

    # 同步
    if device.type == 'cuda':
        torch.cuda.synchronize()

    # 测试推理时间
    n_runs = 100
    start = time.time()
    with torch.no_grad():
        for _ in range(n_runs):
            _ = model_resnet(x)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    end = time.time()

    avg_time = (end - start) / n_runs * 1000  # ms
    throughput = batch_size / (avg_time / 1000)  # images/sec

    print(f"  推理时间: {avg_time:.2f} ms/batch")
    print(f"  吞吐量: {throughput:.1f} images/sec")

    results.append({
        'model': 'ResNet18_65',
        'img_size': img_size,
        'time_ms': avg_time,
        'throughput': throughput
    })

# 显存占用
if device.type == 'cuda':
    x = torch.randn(batch_size, 3, 64, 64).to(device)
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        _ = model_resnet(x)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    mem_resnet_64 = torch.cuda.max_memory_allocated() / 1024 / 1024

    x = torch.randn(batch_size, 3, 224, 224).to(device)
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        _ = model_resnet(x)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    mem_resnet_224 = torch.cuda.max_memory_allocated() / 1024 / 1024

    print(f"\n显存占用 (batch_size={batch_size}):")
    print(f"  64x64:   {mem_resnet_64:.1f} MB")
    print(f"  224x224: {mem_resnet_224:.1f} MB")

# ========== 测试 ViT_B32_65 ==========
print("\n" + "=" * 80)
print("【ViT_B32_65】")
print("=" * 80)

model_vit = client_model('ViT_B32_65')
model_vit = model_vit.to(device)
model_vit.eval()

# 参数量
n_params = sum(p.numel() for p in model_vit.parameters())
n_trainable = sum(p.numel() for p in model_vit.parameters() if p.requires_grad)
print(f"参数量: {n_params:,} ({n_params * 4 / 1024 / 1024:.2f} MB)")

# ViT只支持224x224
img_size = 224
print(f"\n图像尺寸: {img_size}x{img_size} (ViT要求)")

x = torch.randn(batch_size, 3, img_size, img_size).to(device)

# 预热
with torch.no_grad():
    for _ in range(10):
        _ = model_vit(x)

# 同步
if device.type == 'cuda':
    torch.cuda.synchronize()

# 测试推理时间
n_runs = 100
start = time.time()
with torch.no_grad():
    for _ in range(n_runs):
        _ = model_vit(x)
if device.type == 'cuda':
    torch.cuda.synchronize()
end = time.time()

avg_time = (end - start) / n_runs * 1000  # ms
throughput = batch_size / (avg_time / 1000)  # images/sec

print(f"  推理时间: {avg_time:.2f} ms/batch")
print(f"  吞吐量: {throughput:.1f} images/sec")

results.append({
    'model': 'ViT_B32_65',
    'img_size': 224,
    'time_ms': avg_time,
    'throughput': throughput
})

# 显存占用
if device.type == 'cuda':
    x = torch.randn(batch_size, 3, 224, 224).to(device)
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        _ = model_vit(x)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    mem_vit_224 = torch.cuda.max_memory_allocated() / 1024 / 1024

    print(f"\n显存占用 (batch_size={batch_size}):")
    print(f"  224x224: {mem_vit_224:.1f} MB")

# ========== 总结对比 ==========
print("\n" + "=" * 80)
print("【性能对比总结】")
print("=" * 80)

print("\n1. 参数量对比:")
print(f"   ResNet18_65:  ~11M 参数")
print(f"   ViT_B32_65:   ~87M 参数")
print(f"   比例:         ViT是ResNet的 {87/11:.1f}x")

if device.type == 'cuda':
    print("\n2. 显存占用对比 (batch_size=32, 224x224):")
    print(f"   ResNet18_65:  {mem_resnet_224:.1f} MB")
    print(f"   ViT_B32_65:   {mem_vit_224:.1f} MB")
    print(f"   比例:         ViT多占 {(mem_vit_224-mem_resnet_224)/mem_resnet_224*100:.0f}%")

print("\n3. 推理速度对比 (224x224):")
resnet_224_time = [r['time_ms'] for r in results if r['model'] == 'ResNet18_65' and r['img_size'] == 224][0]
vit_224_time = [r['time_ms'] for r in results if r['model'] == 'ViT_B32_65'][0]
print(f"   ResNet18_65:  {resnet_224_time:.2f} ms/batch")
print(f"   ViT_B32_65:   {vit_224_time:.2f} ms/batch")
print(f"   比例:         ViT慢 {vit_224_time/resnet_224_time:.2f}x")

print("\n4. 训练时间估算 (400轮, 假设每轮10秒):")
resnet_224_time_per_batch = resnet_224_time / 1000  # 转换为秒
vit_224_time_per_batch = vit_224_time / 1000
print(f"   ResNet18:     假设 10秒/轮 → 400轮 = 4000秒 = 67分钟")
print(f"   ViT-B/32:     假设 {10 * vit_224_time/resnet_224_time:.1f}秒/轮 → 400轮 = {400 * 10 * vit_224_time/resnet_224_time:.0f}秒 = {400 * 10 * vit_224_time/resnet_224_time/60:.0f}分钟")
print(f"   时间增加:     +{(vit_224_time/resnet_224_time - 1) * 100:.0f}%")

print("\n" + "=" * 80)
print("【建议】")
print("=" * 80)

print("""
根据你的情况 (OfficeHome准确率7% vs DomainNet 30%):

1. 【如果优先解决准确率问题】
   - 建议: 先用ResNet18 + 64x64，调整学习率
   - 原因: 不是模型的问题，是超参数的问题
   - 优势: 训练快，显存占用小

2. 【如果想尝试ViT】
   - 优势: 更强的表达能力，可能提升准确率
   - 劣势: 训练慢3-5倍，显存多占50-100%
   - 建议: 减小batch_size (32→16)，增加训练轮次

3. 【推荐配置】
   OfficeHome (ResNet18):
   - learning_rate = 0.01 (关键!)
   - epoch = 10
   - com_amount = 800
   - batch_size = 50

   OfficeHome (ViT-B/32):
   - learning_rate = 0.01
   - epoch = 10
   - com_amount = 800
   - batch_size = 16 (节省显存)

4. 【时间成本对比】(单次实验)
   - ResNet18:  ~1-2小时
   - ViT-B/32:  ~3-6小时
""")
