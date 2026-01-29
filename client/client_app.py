import flwr as fl
import torch
from client.model import SimpleCNN, train, test
from client.data_loader import load_data

from collections import OrderedDict
from opacus import PrivacyEngine


class FlowerClient(fl.client.NumPyClient):
    def __init__(self, partition_id, num_clients, device):
        self.partition_id = partition_id
        self.num_clients = num_clients
        self.device = device
        self.model = SimpleCNN().to(self.device)
        self.train_loader, self.val_loader, self.test_loader = load_data(partition_id, num_clients)

    def get_parameters(self, config):
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters):
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})

        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        epochs = config.get("local_epochs", 1)
        
        # Instantiate Privacy Engine
        privacy_engine = PrivacyEngine()
        
        train(self.model, self.train_loader, epochs=epochs, device=self.device, privacy_engine=privacy_engine)
        return self.get_parameters(config={}), len(self.train_loader.dataset), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        loss, accuracy = test(self.model, self.test_loader, self.device)
        return loss, len(self.test_loader.dataset), {"accuracy": accuracy}

def client_fn(context: fl.common.Context) -> fl.client.Client:
    """
    Construct a FlowerClient instance.
    """
    # Get partition ID from context (node_id)
    # In simulation, node_id is convertible to int which is the partition_id
    partition_id = int(context.node_config["partition-id"])
    num_clients = int(context.node_config["num-clients"])
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return FlowerClient(partition_id, num_clients, device).to_client()

import os

if __name__ == "__main__":
    # Parse environment variables
    partition_id = int(os.environ.get("PARTITION_ID", 0))
    num_clients = int(os.environ.get("NUM_CLIENTS", 2))
    server_address = os.environ.get("SERVER_ADDRESS", "127.0.0.1:8080")
    
    print(f"Starting client {partition_id}/{num_clients} connecting to {server_address}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    client = FlowerClient(partition_id, num_clients, device).to_client()
    
    # Load Root CA
    try:
        with open(".cache/certificates/ca.crt", "rb") as f:
            root_certificates = f.read()
        print("Root CA loaded for TLS.")
    except FileNotFoundError:
        print("Root CA not found. Running in insecure mode.")
        root_certificates = None

    # Start NumPyClient
    fl.client.start_client(
        server_address=server_address,
        client=client,
        root_certificates=root_certificates, # Secure connection
    )
