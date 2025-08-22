import os
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms, models
from DogsDataset import DogsDataset

def get_transforms(img_size: int = 224):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

def main():
    print("Starting training script...")  # confirm script is running
    here = os.path.dirname(__file__)
    images_dir = os.path.join(os.path.dirname(here), 'train')
    train_csv = os.path.join(here, 'labels', 'train.csv')
    val_csv = os.path.join(here, 'labels', 'val.csv')
    model_dir = os.path.join(here, 'model')
    os.makedirs(model_dir, exist_ok=True)
    print("Directories and paths set.")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    transform = get_transforms(64)  # MAKE IT TO 224
    print("Loading datasets...")
    train_ds = DogsDataset(images_dir, train_csv, transform)
    val_ds = DogsDataset(images_dir, val_csv, transform)
    print(f"Number of classes: {len(train_ds.idx_to_breed)}")

    num_classes = len(train_ds.idx_to_breed)

    print("Initializing model...")
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(device)
    print("Model ready.")

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_val_acc = 0.0
    epochs = 1 # MAKE IT TO 2

    print("Starting training loop...")
    for epoch in range(epochs):
        print(f"Epoch {epoch+1}/{epochs}...")
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, preds = outputs.max(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, preds = outputs.max(1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
        val_acc = val_correct / max(val_total, 1)

        print(f"Epoch {epoch+1}/{epochs} - loss: {train_loss:.4f} - acc: {train_acc:.4f} - val_acc: {val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(model_dir, 'model.pth'))
            with open(os.path.join(model_dir, 'classes.json'), 'w', encoding='utf-8') as f:
                json.dump(train_ds.idx_to_breed, f, ensure_ascii=False, indent=2)
            print("Saved new best model.")

    print("Training complete.")


if __name__ == '__main__':
    print("Running train.py...")
    main()
