#!/usr/bin/env python3
"""
Visualize the dataset to verify the images are loaded correctly.
"""

import os
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np

def visualize_dataset():
    """Display sample images from the dataset"""
    
    # Create subplot grid
    fig, axes = plt.subplots(2, 4, figsize=(15, 8))
    fig.suptitle('Sample Dataset Images', fontsize=16)
    
    # Load and display real images
    real_train_path = "data/train/real"
    real_files = [f for f in os.listdir(real_train_path) if f.endswith(('.jpg', '.jpeg', '.png'))][:4]
    
    for i, filename in enumerate(real_files):
        img_path = os.path.join(real_train_path, filename)
        img = Image.open(img_path)
        axes[0, i].imshow(img)
        axes[0, i].set_title(f'Real: {filename}', fontsize=10)
        axes[0, i].axis('off')
    
    # Load and display AI images
    ai_train_path = "data/train/ai"
    ai_files = [f for f in os.listdir(ai_train_path) if f.endswith(('.jpg', '.jpeg', '.png'))][:4]
    
    for i, filename in enumerate(ai_files):
        img_path = os.path.join(ai_train_path, filename)
        img = Image.open(img_path)
        axes[1, i].imshow(img)
        axes[1, i].set_title(f'AI: {filename}', fontsize=10)
        axes[1, i].axis('off')
    
    # Hide unused subplots
    for i in range(len(ai_files), 4):
        axes[1, i].axis('off')
    
    plt.tight_layout()
    plt.savefig('dataset_preview.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Dataset visualization saved as 'dataset_preview.png'")

def dataset_stats():
    """Print dataset statistics"""
    paths = {
        'train/real': 'data/train/real',
        'train/ai': 'data/train/ai', 
        'val/real': 'data/val/real',
        'val/ai': 'data/val/ai'
    }
    
    print("\nDETAILED DATASET STATISTICS")
    print("=" * 40)
    
    total_images = 0
    for split_type, path in paths.items():
        if os.path.exists(path):
            files = [f for f in os.listdir(path) if f.endswith(('.jpg', '.jpeg', '.png'))]
            count = len(files)
            total_images += count
            print(f"{split_type:<12}: {count:>3} images")
            
            if files:
                # Check image dimensions
                sample_img = Image.open(os.path.join(path, files[0]))
                print(f"             Sample size: {sample_img.size}")
        else:
            print(f"{split_type:<12}: Directory not found")
    
    print("-" * 40)
    print(f"{'Total':<12}: {total_images:>3} images")
    
    # Check if dataset is balanced
    train_real = len([f for f in os.listdir('data/train/real') if f.endswith(('.jpg', '.jpeg', '.png'))])
    train_ai = len([f for f in os.listdir('data/train/ai') if f.endswith(('.jpg', '.jpeg', '.png'))])
    
    if train_real > 0 and train_ai > 0:
        balance_ratio = min(train_real, train_ai) / max(train_real, train_ai)
        print(f"\nClass balance ratio: {balance_ratio:.2f}")
        if balance_ratio < 0.5:
            print("⚠️  Warning: Dataset is imbalanced. Consider adding more samples to the smaller class.")
        else:
            print("✓ Dataset appears reasonably balanced.")

if __name__ == "__main__":
    print("Dataset Visualization and Statistics")
    print("=" * 35)
    
    # Check if dataset exists
    if not os.path.exists('data'):
        print("Error: 'data' directory not found. Please run setup_dataset.py first.")
        exit(1)
    
    dataset_stats()
    
    try:
        visualize_dataset()
    except Exception as e:
        print(f"\nVisualization failed: {e}")
        print("This might happen if running in a headless environment.")
        print("The dataset statistics above should still be useful.")