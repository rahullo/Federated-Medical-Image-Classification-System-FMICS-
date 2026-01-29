import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int = 2):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)
        self.pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()

    def forward(self, x):
        # Input shape: (B, 1, 28, 28)
        x = self.pool(self.relu(self.conv1(x))) # -> (B, 16, 14, 14)
        x = self.pool(self.relu(self.conv2(x))) # -> (B, 32, 7, 7)
        x = x.view(-1, 32 * 7 * 7)              # Flatten
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

def train(model, train_loader, epochs, device, privacy_engine=None):
    """
    Train the model on the training set.
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    
    # Differential Privacy Integration
    if privacy_engine is not None:
        model, optimizer, train_loader = privacy_engine.make_private_with_epsilon(
            module=model,
            optimizer=optimizer,
            data_loader=train_loader,
            target_epsilon=50.0, # High epsilon for initial prototype, tighten later
            target_delta=1e-5,
            epochs=epochs,
            max_grad_norm=1.0,
        )

    model.train()
    for _ in range(epochs):
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            # labels from medmnist might be (B, 1), need (B)
            labels = labels.squeeze().long()
            
            optimizer.zero_grad()
            output = model(images)
            loss = criterion(output, labels)
            loss.backward()
            optimizer.step()

def test(model, test_loader, device):
    """
    Validate the network on the entire test set.
    """
    criterion = nn.CrossEntropyLoss()
    correct, total, loss = 0, 0, 0.0
    model.eval()
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            labels = labels.squeeze().long()
            
            outputs = model(images)
            loss += criterion(outputs, labels).item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = correct / total
    avg_loss = loss / len(test_loader)
    return avg_loss, accuracy
