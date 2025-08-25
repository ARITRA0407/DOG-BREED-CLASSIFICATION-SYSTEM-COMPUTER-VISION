import os
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms, models
from DogsDataset import DogsDataset

# This function defines the image transformations for training and validation.
def get_transforms(img_size: int = 128, train: bool = True):
    if train:
        return transforms.Compose([
            # Resizes the input image to the specified size (128x128).
            transforms.Resize((img_size, img_size)),
            # Converts the image to a PyTorch tensor.
            transforms.ToTensor(),
            # Normalizes the tensor using the ImageNet mean and standard deviation.
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            # Resizes the input image to the specified size (128x128).
            transforms.Resize((img_size, img_size)),
            # Converts the image to a PyTorch tensor.
            transforms.ToTensor(),
            # Normalizes the tensor using the ImageNet mean and standard deviation.
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

# This is the main function where the training loop is defined.
def main():
    print("Starting training script...")
    here = os.path.dirname(__file__)
    images_dir = os.path.join(os.path.dirname(here), 'train')
    train_csv = os.path.join(here, 'labels', 'train.csv')
    val_csv = os.path.join(here, 'labels', 'val.csv')
    model_dir = os.path.join(here, 'model')
    os.makedirs(model_dir, exist_ok=True)
    print("Directories and paths set.")

    # Sets the device to 'cuda' if a GPU is available, otherwise uses 'cpu'.
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    print("Loading datasets...")
    # Initializes the training dataset with the new image size and simplified transforms.
    train_ds = DogsDataset(images_dir, train_csv, get_transforms(128, train=True))
    # Initializes the validation dataset with the new image size and simplified transforms.
    val_ds = DogsDataset(images_dir, val_csv, get_transforms(128, train=False))
    print(f"Number of classes: {len(train_ds.idx_to_breed)}")

    num_classes = len(train_ds.idx_to_breed)

    print("Initializing model...")
    # Loads a smaller, faster model (mobilenet_v3_small) with pre-trained weights.
    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    # Replaces the final classification layer to match the number of classes in our dataset.
    model.classifier[3] = nn.Linear(in_features=1024, out_features=num_classes)
    # Moves the model to the specified device (GPU or CPU).
    model = model.to(device)
    print("Model ready.")

    # Initializes the data loader for the training set with a smaller batch size and multiple workers.
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=4)
    # Initializes the data loader for the validation set with a smaller batch size and multiple workers.
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=4)

    # Defines the loss function for the training process.
    criterion = nn.CrossEntropyLoss()
    # Defines the optimizer to update the model parameters during training.
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    # Initializes a learning rate scheduler to adjust the learning rate during training.
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    best_val_acc = 0.0
    # Sets the number of training epochs to 1.
    epochs = 1 

    print("Starting training loop...")
    # This loop runs for the specified number of epochs (now 1).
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

        scheduler.step()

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

