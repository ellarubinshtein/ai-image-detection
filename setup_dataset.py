#!/usr/bin/env python3
"""
Dataset setup script for AI detection project.
This script helps download sample images for testing the AI detection model.
"""

import os
import requests
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from io import BytesIO
import time

def create_sample_images():
    """Create sample synthetic images for testing"""
    print("Creating sample images for testing...")
    
    # Create some sample "real" images (simple patterns)
    real_samples = [
        np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8),  # Random noise
        np.zeros((224, 224, 3), dtype=np.uint8) + 128,  # Gray image
        np.gradient(np.linspace(0, 255, 224))[:, np.newaxis, np.newaxis] * np.ones((1, 224, 3)),  # Gradient
    ]
    
    # Add some texture to make them more realistic
    for i, img_array in enumerate(real_samples):
        img_array = img_array.astype(np.uint8)
        # Add some natural variation
        noise = np.random.normal(0, 10, img_array.shape).astype(np.int16)
        img_array = np.clip(img_array.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        img = Image.fromarray(img_array)
        img.save(f'data/train/real/sample_real_{i+1}.jpg')
        
        # Also save to validation set
        img.save(f'data/val/real/sample_real_{i+1}.jpg')
    
    # Create some sample "AI" images (more structured patterns that might mimic AI artifacts)
    ai_samples = []
    
    # Pattern 1: Checkerboard with slight variations
    checkerboard = np.zeros((224, 224, 3), dtype=np.uint8)
    for i in range(0, 224, 16):
        for j in range(0, 224, 16):
            if (i//16 + j//16) % 2 == 0:
                checkerboard[i:i+16, j:j+16] = [200, 150, 100]
            else:
                checkerboard[i:i+16, j:j+16] = [100, 150, 200]
    ai_samples.append(checkerboard)
    
    # Pattern 2: Circular patterns (common in some AI generation artifacts)
    circular = np.zeros((224, 224, 3), dtype=np.uint8)
    center_x, center_y = 112, 112
    for i in range(224):
        for j in range(224):
            distance = np.sqrt((i - center_x)**2 + (j - center_y)**2)
            intensity = int(127 * (1 + np.sin(distance * 0.1)))
            circular[i, j] = [intensity, intensity//2, intensity//3]
    ai_samples.append(circular)
    
    # Pattern 3: Periodic noise (AI models sometimes create periodic artifacts)
    periodic = np.zeros((224, 224, 3), dtype=np.uint8)
    for i in range(224):
        for j in range(224):
            val = int(127 * (1 + np.sin(i * 0.2) * np.cos(j * 0.2)))
            periodic[i, j] = [val, val, val]
    ai_samples.append(periodic)
    
    for i, img_array in enumerate(ai_samples):
        # Add subtle AI-like artifacts
        img_array = img_array.astype(np.float32)
        # Add periodic noise that might be characteristic of AI generation
        periodic_noise = 5 * np.sin(img_array * 0.05) * np.cos(img_array * 0.03)
        img_array = np.clip(img_array + periodic_noise, 0, 255).astype(np.uint8)
        
        img = Image.fromarray(img_array)
        img.save(f'data/train/ai/sample_ai_{i+1}.jpg')
        
        # Also save to validation set
        img.save(f'data/val/ai/sample_ai_{i+1}.jpg')
    
    print("Sample images created successfully!")

def download_sample_from_url(url, filename, folder):
    """Download an image from URL and save it"""
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            img = Image.open(BytesIO(response.content))
            img = img.convert('RGB')  # Ensure RGB format
            img = img.resize((224, 224))  # Resize to expected dimensions
            img.save(os.path.join(folder, filename))
            return True
    except Exception as e:
        print(f"Failed to download {url}: {e}")
        return False
    return False

def setup_sample_dataset():
    """Set up a basic sample dataset for testing"""
    print("Setting up sample dataset...")
    
    # Sample URLs for real images (these are public domain/creative commons)
    real_image_urls = [
        "https://picsum.photos/224/224?random=1",  # Lorem Picsum - generates random photos
        "https://picsum.photos/224/224?random=2",
        "https://picsum.photos/224/224?random=3",
        "https://picsum.photos/224/224?random=4",
        "https://picsum.photos/224/224?random=5",
    ]
    
    print("Downloading sample real images...")
    for i, url in enumerate(real_image_urls):
        success_train = download_sample_from_url(url, f"real_sample_{i+1}.jpg", "data/train/real")
        time.sleep(1)  # Be respectful to the server
        success_val = download_sample_from_url(url, f"real_sample_{i+1}.jpg", "data/val/real")
        time.sleep(1)
        
        if success_train and success_val:
            print(f"  Downloaded real sample {i+1}")
    
    # Create synthetic AI-like images
    create_sample_images()
    
    # Print dataset summary
    train_real = len(os.listdir("data/train/real"))
    train_ai = len(os.listdir("data/train/ai"))
    val_real = len(os.listdir("data/val/real"))
    val_ai = len(os.listdir("data/val/ai"))
    
    print("\n" + "="*50)
    print("DATASET SUMMARY")
    print("="*50)
    print(f"Training set:")
    print(f"  Real images: {train_real}")
    print(f"  AI images: {train_ai}")
    print(f"Validation set:")
    print(f"  Real images: {val_real}")
    print(f"  AI images: {val_ai}")
    print("\nDataset structure:")
    print("data/")
    print("├── train/")
    print("│   ├── real/")
    print("│   └── ai/")
    print("└── val/")
    print("    ├── real/")
    print("    └── ai/")

def main():
    print("AI Detection Dataset Setup")
    print("=" * 30)
    
    # Check if directories exist
    required_dirs = ["data/train/real", "data/train/ai", "data/val/real", "data/val/ai"]
    for dir_path in required_dirs:
        if not os.path.exists(dir_path):
            print(f"Directory {dir_path} not found. Please run this script from the project root.")
            return
    
    setup_sample_dataset()
    
    print("\n" + "="*50)
    print("NEXT STEPS:")
    print("="*50)
    print("1. Run your ai_det.py script to test with this sample dataset")
    print("2. For better results, consider using larger datasets like:")
    print("   - CIFAR-10 (real images)")
    print("   - Generated images from GANs/Stable Diffusion")
    print("   - Kaggle datasets for AI-generated image detection")
    print("3. You can replace the sample images with your own dataset")
    print("   following the same directory structure")

if __name__ == "__main__":
    main()