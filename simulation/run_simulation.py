import flwr as fl
import torch
from client.client_app import FlowerClient
from server.strategy import get_strategy # Will implement this next

def client_fn(cid: str) -> fl.client.Client:
    """
    Create a Flower client representing a single organization.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # In this simulation, we hardcode 10 clients for now
    # cid is '0', '1', ...
    return FlowerClient(partition_id=int(cid), num_clients=10, device=device)

def run_simulation():
    NUM_CLIENTS = 10
    
    # Define strategy
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0, # Sample 100% of available clients
        fraction_evaluate=0.5, # Sample 50% of available clients
        min_fit_clients=5,
        min_evaluate_clients=5,
        min_available_clients=NUM_CLIENTS,
        initial_parameters=None,
    )

    # Start simulation
    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=5),
        strategy=strategy,
        client_resources={"num_cpus": 1, "num_gpus": 0.0}, # Adjust based on machine
    )

if __name__ == "__main__":
    run_simulation()
