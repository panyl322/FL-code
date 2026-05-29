"""
测试输出是否正常
"""
import sys
from datetime import datetime

print("\n" + "="*80)
print(f"[测试] {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)
print("如果你能看到这条消息，说明输出正常")
print("="*80)

print("\n现在检查 EXPERIMENTS 列表...")

# 读取main.py看看配置
with open('main.py', 'r', encoding='utf-8') as f:
    content = f.read()
    if 'EXPERIMENTS = [' in content:
        print("找到 EXPERIMENTS 列表")
        # 简单统计实验数量
        count = content.count('("example_code')
        print(f"总共配置了 {count} 个实验")
    else:
        print("未找到 EXPERIMENTS 列表")

print("\n" + "="*80)
