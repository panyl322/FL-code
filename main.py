"""
联邦学习批量实验运行器

依次运行所有配置的实验，训练信息直接输出
"""

import sys
import io
import subprocess
import os
import re
from datetime import datetime

# UTF-8编码
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# ==================== 实验配置 ====================
# 格式：(脚本名, 数据集, n_client, rule, rule_arg, act_prob)
EXPERIMENTS = [
    # CIFAR100 实验
    ("example_code_cifar100.py", "CIFAR100", 100, "Dirichlet", 0.6, 0.10),
    ("example_code_cifar100.py", "CIFAR100", 100, "Dirichlet", 0.1, 0.10),
    ("example_code_cifar100.py", "CIFAR100", 100, "Pathological", 10, 0.10),
    ("example_code_cifar100.py", "CIFAR100", 100, "Pathological", 20, 0.10),

]


def modify_script(script_path, n_client, rule, rule_arg, act_prob):
    """修改脚本参数"""
    with open(script_path, 'r', encoding='utf-8') as f:
        content = f.read()

    content = re.sub(r'n_client\s*=\s*\d+', f"n_client = {n_client}", content)
    content = re.sub(r"rule='[^']*'", f"rule='{rule}'", content)
    content = re.sub(r"rule_arg=[^,)\s]+", f"rule_arg={rule_arg}", content)
    content = re.sub(r"act_prob\s*=\s*[\d.]+", f"act_prob = {act_prob}", content)

    return content


def main():
    """主函数"""
    # 使用sys.stdout.write确保立即输出
    sys.stdout.write(f"\n{'='*80}\n")
    sys.stdout.write(f"[批量实验启动器] {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    sys.stdout.write(f"总共 {len(EXPERIMENTS)} 个实验待运行\n")
    sys.stdout.write(f"{'='*80}\n\n")
    sys.stdout.flush()

    results = []
    for i, (script, dataset, n_client, rule, rule_arg, act_prob) in enumerate(EXPERIMENTS, 1):
        temp_script = f"temp_{os.path.basename(script)}"

        try:
            # 修改脚本
            modified_content = modify_script(script, n_client, rule, rule_arg, act_prob)

            # 写入临时脚本
            with open(temp_script, 'w', encoding='utf-8') as f:
                f.write(modified_content)

            # 显示当前实验信息（更醒目）
            sys.stdout.write(f"\n{'='*80}\n")
            sys.stdout.write(f"[实验 {i}/{len(EXPERIMENTS)}] {dataset}\n")
            sys.stdout.write(f"  参数: {n_client}客户端 | {rule}({rule_arg}) | 参与率={act_prob}\n")
            sys.stdout.write(f"{'='*80}\n\n")
            sys.stdout.flush()

            # 运行（直接输出到控制台，可以看到训练进度）
            result = subprocess.run([sys.executable, temp_script])

            results.append((dataset, n_client, rule, rule_arg, result.returncode == 0))

        except KeyboardInterrupt:
            sys.stdout.write(f"\n\n[中断] 用户停止\n")
            sys.stdout.flush()
            break
        except Exception as e:
            sys.stdout.write(f"\n[错误] {e}\n")
            sys.stdout.flush()
            results.append((dataset, n_client, rule, rule_arg, False))
        finally:
            if os.path.exists(temp_script):
                os.remove(temp_script)

    # 结果摘要
    print("\n" + "="*80)
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] 实验完成")
    print("="*80)

    success_count = sum(1 for *_, _, _, _, success in results if success)
    fail_count = len(results) - success_count

    for dataset, n_client, rule, rule_arg, success in results:
        status = "✅" if success else "❌"
        print(f"{status} {dataset:20} | {n_client:3}客户端 | {rule:10}({rule_arg})")

    print("="*80)
    print(f"总计: {len(results)} 个实验 | ✅ 成功: {success_count} | ❌ 失败: {fail_count}")
    print("="*80)


if __name__ == '__main__':
    main()
