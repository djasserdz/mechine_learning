import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix, classification_report

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load MNIST dataset
transform = transforms.Compose([
    transforms.ToTensor(),  # Converts to [0,1] and adds channel dimension
])

# Download and load training data
train_dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)

# Split training data into train and validation (5000 validation samples)
train_size = 55000
val_size = 5000
train_dataset, val_dataset = random_split(train_dataset, [train_size, val_size])

# Create data loaders
batch_size = 32
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# Print dataset sizes
print(f"Train size: {len(train_dataset)}")
print(f"Validation size: {len(val_dataset)}")
print(f"Test size: {len(test_dataset)}")

# Define the CNN model
class MNISTCNN(nn.Module):
    def __init__(self):
        super(MNISTCNN, self).__init__()
        self.conv_layers = nn.Sequential(
            # First conv block: Conv2d(1, 32, 3) -> ReLU -> MaxPool2d(2)
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=0),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Second conv block: Conv2d(32, 64, 3) -> ReLU -> MaxPool2d(2)
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=0),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        
        # Calculate the flattened size after conv layers
        # Input: 28x28 -> Conv3x3 -> 26x26 -> MaxPool2x2 -> 13x13
        # -> Conv3x3 -> 11x11 -> MaxPool2x2 -> 5x5 (floor)
        # 64 channels * 5 * 5 = 1600
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 5 * 5, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )
    
    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x

# Initialize model, loss, optimizer
model = MNISTCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print(model)

# Training function
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

# Validation function
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc, np.array(all_preds), np.array(all_labels)

# Training loop
num_epochs = 10
history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

print("\nStarting training...")
for epoch in range(num_epochs):
    train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
    val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
    
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)
    
    print(f"Epoch {epoch+1}/{num_epochs} - "
          f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} - "
          f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

# Final evaluation on test set
test_loss, test_acc, test_preds, test_labels = evaluate(model, test_loader, criterion, device)
print(f"\nTest Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}")

# Also evaluate on train and validation for comparison
_, _, train_preds, train_labels = evaluate(model, train_loader, criterion, device)
_, _, val_preds, val_labels = evaluate(model, val_loader, criterion, device)

# Print detailed metrics
def print_metrics(name, true_labels, pred_labels):
    print(f"\n------- {name} ----------")
    print(f"accuracy  : {accuracy_score(true_labels, pred_labels):.4f}")
    print(f"precision : {precision_score(true_labels, pred_labels, average='weighted'):.4f}")
    print(f"recall    : {recall_score(true_labels, pred_labels, average='weighted'):.4f}")
    print(f"f1 score  : {f1_score(true_labels, pred_labels, average='weighted'):.4f}")

print_metrics("train", train_labels, train_preds)
print_metrics("validation", val_labels, val_preds)
print_metrics("test", test_labels, test_preds)

# Classification report for test set
print("\nClassification Report (Test Set):")
print(classification_report(test_labels, test_preds))

# Plot training history
def plot_history(history):
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    
    # Accuracy
    axes[0].plot(history['train_acc'], label='train_accuracy')
    axes[0].plot(history['val_acc'], label='val_accuracy')
    axes[0].set_title('Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Loss
    axes[1].plot(history['train_loss'], label='train_loss')
    axes[1].plot(history['val_loss'], label='val_loss')
    axes[1].set_title('Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.show()

plot_history(history)

# Confusion matrix
cm = confusion_matrix(test_labels, test_preds)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=range(10), yticklabels=range(10))
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('MNIST Confusion Matrix')
plt.show()

# Show misclassified examples (7 predicted as 2)
mask = (test_labels == 7) & (test_preds == 2)
indices = np.where(mask)[0]
print(f"\nNumber of mistakes (7 predicted as 2): {len(indices)}")

# Get test images for visualization
test_images = []
test_labels_list = []
for images, labels in test_loader:
    test_images.append(images.numpy())
    test_labels_list.append(labels.numpy())
test_images = np.concatenate(test_images)
test_labels_list = np.concatenate(test_labels_list)

if len(indices) > 0:
    plt.figure(figsize=(10, 4))
    for i, idx in enumerate(indices):
        plt.subplot(1, len(indices), i + 1)
        plt.imshow(test_images[idx].squeeze(), cmap='gray')
        plt.title(f"True: 7\nPred: 2")
        plt.axis('off')
    plt.show()

# Save model
torch.save(model.state_dict(), 'mnist_cnn.pth')
print("\nModel saved as 'mnist_cnn.pth'")