import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
import medmnist
from medmnist import INFO

def load_data(partition_id: int, num_clients: int, batch_size: int = 32):
    """
    Load PneumoniaMNIST data and partition it for a specific client.
    
    Args:
        partition_id (int): The ID of the client (0 to num_clients-1).
        num_clients (int): Total number of clients.
        batch_size (int): Batch size for the DataLoader.
        
    Returns:
        Tuple[DataLoader, DataLoader, DataLoader]: Train, Validation, and Test loaders.
    """
    data_flag = 'pneumoniamnist'
    info = INFO[data_flag]
    DataClass = getattr(medmnist, info['python_class'])

    # Preprocessing
    data_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[.5], std=[.5])
    ])


    # Download and load datasets
    # training set
    train_ds = DataClass(split='train', transform=data_transform, download=True)
    # validation set (global, or we could split it too)
    val_ds = DataClass(split='val', transform=data_transform, download=True)
    # test set
    test_ds = DataClass(split='test', transform=data_transform, download=True)

    # Partitioning the Training Set
    # Simple IID partitioning for now
    len_train = len(train_ds)
    partition_size = len_train // num_clients
    lengths = [partition_size] * num_clients
    # Add remainder to the last client if any
    if sum(lengths) < len_train:
        lengths[-1] += len_train - sum(lengths)
        
    partitions = random_split(train_ds, lengths, generator=torch.Generator().manual_seed(42))
    client_train_ds = partitions[partition_id]
    
    # Create DataLoaders
    train_loader = DataLoader(client_train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size) # Use global val for now or split
    test_loader = DataLoader(test_ds, batch_size=batch_size)
    
    return train_loader, val_loader, test_loader
