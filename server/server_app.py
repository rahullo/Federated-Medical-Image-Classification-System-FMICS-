import flwr as fl
from strategy import get_strategy
import os

def start_server():
    # Load strategy
    strategy = get_strategy()

    # Get configuration from environment variables or defaults
    num_rounds = int(os.environ.get("NUM_ROUNDS", 5))
    server_address = os.environ.get("SERVER_ADDRESS", "0.0.0.0:8080")

    print(f"Starting server at {server_address} for {num_rounds} rounds...")

    # Start Flower server
    fl.server.start_server(
        server_address=server_address,
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
    )

if __name__ == "__main__":
    start_server()
