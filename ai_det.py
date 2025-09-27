import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from PIL import Image
import numpy as np
import os
import cv2

# -------------------------------
# 1. Noise extraction function
# -------------------------------
def extract_noise(image):
    """
    Extracts high-frequency noise using a Laplacian filter.
    Input: PIL image
    Output: numpy array of noise pattern
    """
    img = np.array(image.convert('RGB'))
    img_gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    laplacian = cv2.Laplacian(img_gray, cv2.CV_64F)
    # Normalize to 0-1
    laplacian = (laplacian - laplacian.min()) / (laplacian.max() - laplacian.min() + 1e-8)
    return laplacian.astype(np.float32)

# -------------------------------
# 2. Custom Dataset
# -------------------------------
class NoiseDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.samples = []
        self.labels = []
        self.transform = transform
        
        for label, folder in enumerate(['real', 'ai']):
            folder_path = os.path.join(root_dir, folder)
            for fname in os.listdir(folder_path):
                self.samples.append(os.path.join(folder_path, fname))
                self.labels.append(label)
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path = self.samples[idx]
        label = self.labels[idx]
        img = Image.open(img_path)
        noise = extract_noise(img)
        noise = np.expand_dims(noise, axis=0)  # Add channel dimension
        if self.transform:
            noise = self.transform(noise)
        return torch.tensor(noise, dtype=torch.float32), torch.tensor(label, dtype=torch.long)

# -------------------------------
# 3. DataLoaders
# -------------------------------
transform = transforms.Compose([
    transforms.Resize((224,224))
])

train_dataset = NoiseDataset('data/train', transform=transform)
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

val_dataset = NoiseDataset('data/val', transform=transform)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

# -------------------------------
# 4. Simple CNN for noise patterns
# -------------------------------
class NoiseCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2,2)
        self.fc1 = nn.Linear(32*56*56, 128)
        self.fc2 = nn.Linear(128, 2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.fc2(x)
        return x

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = NoiseCNN().to(device)

# -------------------------------
# 5. Loss and optimizer
# -------------------------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# -------------------------------
# 6. Training loop
# -------------------------------
for epoch in range(10):
    model.train()
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch+1} done")

# -------------------------------
# 7. Evaluation
# -------------------------------
model.eval()
correct, total = 0, 0
with torch.no_grad():
    for images, labels in val_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (preds == labels).sum().item()

print(f'Validation Accuracy: {100*correct/total:.2f}%')
