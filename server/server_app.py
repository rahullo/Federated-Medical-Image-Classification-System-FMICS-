import flwr as fl
from strategy import get_strategy
import os

def start_server():
    # Load strategy
    strategy = get_strategy()

    # Get configuration from environment variables or defaults
    num_rounds = int(os.environ.get("NUM_ROUNDS", 5))
    server_address = os.environ.get("SERVER_ADDRESS", "0.0.0.0:8080")

    # Load certificates
    try:
        with open(".cache/certificates/ca.crt", "rb") as f:
            ca_cert_data = f.read()
        with open(".cache/certificates/server.crt", "rb") as f:
            server_cert_data = f.read()
        with open(".cache/certificates/server.key", "rb") as f:
            server_key_data = f.read()
            
        certificates = (
             ca_cert_data,
             server_cert_data,
             server_key_data
        )
        print("TLS Certificates loaded successfully.")
    except FileNotFoundError:
        print("Certificates not found. Running in insecure mode.")
        certificates = None

    print(f"Starting server at {server_address} for {num_rounds} rounds...")

    # Start Flower server
    fl.server.start_server(
        server_address=server_address,
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
        certificates=certificates, # Secure connection
    )


if __name__ == "__main__":
    start_server()
