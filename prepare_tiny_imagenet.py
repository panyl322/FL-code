"""
Generate train_list.txt and val_list.txt for Tiny ImageNet dataset

Usage:
    python prepare_tiny_imagenet.py

Requirements:
    Tiny ImageNet dataset should be extracted to: Folder/Data/Raw/tiny-imagenet-200/
"""

import os
from pathlib import Path

# Configuration
DATA_PATH = 'Folder/Data/Raw/tiny-imagenet-200/'
TRAIN_LIST_OUTPUT = 'train_list.txt'
VAL_LIST_OUTPUT = 'val_list.txt'

def generate_train_list():
    """Generate train_list.txt from train directory"""
    train_dir = os.path.join(DATA_PATH, 'train')
    wnids_file = os.path.join(DATA_PATH, 'wnids.txt')

    # Read all wnids and create label mapping
    if not os.path.exists(wnids_file):
        print(f"Error: {wnids_file} not found!")
        return None

    with open(wnids_file, 'r') as f:
        wnids = [line.strip() for line in f.readlines()]

    wnid_to_label = {wnid: idx for idx, wnid in enumerate(wnids)}
    print(f"Found {len(wnids)} classes")

    # Generate train list
    train_list = []
    train_dir_path = Path(train_dir)

    if not train_dir_path.exists():
        print(f"Error: {train_dir} not found!")
        return None

    # Iterate through each class directory
    for wnid in sorted(wnids):
        class_dir = train_dir_path / wnid / 'images'
        if not class_dir.exists():
            print(f"Warning: {class_dir} not found, skipping...")
            continue

        # Get all images in this class
        for img_file in sorted(class_dir.glob('*.JPEG')):
            # Format: train/n01443537/images/n01443537_0.JPEG 0
            relative_path = f"train/{wnid}/images/{img_file.name}"
            label = wnid_to_label[wnid]
            train_list.append(f"{relative_path} {label}")

    print(f"Generated {len(train_list)} training entries")
    return train_list


def generate_val_list():
    """Generate val_list.txt from val directory and val_annotations.txt"""
    val_dir = os.path.join(DATA_PATH, 'val')
    val_annotations_file = os.path.join(DATA_PATH, 'val', 'val_annotations.txt')
    wnids_file = os.path.join(DATA_PATH, 'wnids.txt')

    # Read all wnids and create label mapping
    if not os.path.exists(wnids_file):
        print(f"Error: {wnids_file} not found!")
        return None

    with open(wnids_file, 'r') as f:
        wnids = [line.strip() for line in f.readlines()]

    wnid_to_label = {wnid: idx for idx, wnid in enumerate(wnids)}

    # Read val_annotations.txt
    # Format: filename \t wnid \t ...
    if not os.path.exists(val_annotations_file):
        print(f"Error: {val_annotations_file} not found!")
        return None

    val_img_to_wnid = {}
    with open(val_annotations_file, 'r') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                filename = parts[0]
                wnid = parts[1]
                val_img_to_wnid[filename] = wnid

    # Generate val list
    val_list = []
    val_images_dir = Path(val_dir) / 'images'

    if not val_images_dir.exists():
        print(f"Error: {val_images_dir} not found!")
        return None

    for img_file in sorted(val_images_dir.glob('*.JPEG')):
        if img_file.name in val_img_to_wnid:
            wnid = val_img_to_wnid[img_file.name]
            label = wnid_to_label[wnid]
            # Format: val/images/val_0.JPEG 0
            relative_path = f"val/images/{img_file.name}"
            val_list.append(f"{relative_path} {label}")
        else:
            print(f"Warning: No annotation found for {img_file.name}, skipping...")

    print(f"Generated {len(val_list)} validation entries")
    return val_list


def main():
    print("="*70)
    print("Tiny ImageNet Data List Generator")
    print("="*70)
    print(f"\nData path: {DATA_PATH}")

    # Check if data directory exists
    if not os.path.exists(DATA_PATH):
        print(f"\nError: {DATA_PATH} not found!")
        print("Please download and extract Tiny ImageNet first.")
        print("\nDownload from: https://image-net.org/download.php")
        print("Extract to: Folder/Data/Raw/tiny-imagenet-200/")
        return

    # Generate train list
    print("\n[1/2] Generating train_list.txt...")
    train_list = generate_train_list()
    if train_list is None:
        return

    # Generate val list
    print("\n[2/2] Generating val_list.txt...")
    val_list = generate_val_list()
    if val_list is None:
        return

    # Write to files
    train_output = os.path.join(DATA_PATH, TRAIN_LIST_OUTPUT)
    val_output = os.path.join(DATA_PATH, VAL_LIST_OUTPUT)

    print(f"\nWriting files...")
    with open(train_output, 'w') as f:
        f.write('\n'.join(train_list))
    print(f"  ✓ {train_output}")

    with open(val_output, 'w') as f:
        f.write('\n'.join(val_list))
    print(f"  ✓ {val_output}")

    print("\n" + "="*70)
    print("Success! Generated files:")
    print(f"  - {train_output} ({len(train_list)} entries)")
    print(f"  - {val_output} ({len(val_list)} entries)")
    print("="*70)


if __name__ == '__main__':
    main()
