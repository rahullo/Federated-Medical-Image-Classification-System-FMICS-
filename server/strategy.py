import flwr as fl

# We can customize the strategy here later (e.g., custom metrics aggregation)
def get_strategy():
    return fl.server.strategy.FedAvg()
