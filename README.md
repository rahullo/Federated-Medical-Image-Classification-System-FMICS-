# Federated Medical Image Classification System (FMICS)

A privacy-preserving federated learning system for medical image classification using Flower, PyTorch, and MedMNIST.
# Federated Medical Image Classification System (FMICS)

A privacy-preserving federated learning system for medical image classification using Flower, PyTorch, and MedMNIST.

## System Architecture: How It Works

### 1. Federated Learning (The Core)
**What it does:** Trains a global AI model across multiple hospitals (clients) without moving patient data.
**How:**
- **Server**: Orchestrates the training. Sends the global model to clients.
- **Clients**: Receive the model, train it locally on their private data (`PneumoniaMNIST`), and send back *updates* (gradients/weights), not data.
- **Aggregation**: Server averages the updates (FedAvg) to improve the global model.

### 2. Privacy (Differential Privacy)
**What it does:** Guarantees that the global model cannot memorize or leak specific patient details.
**How:**
- **Opacus**: We wrap the client's optimizer.
- **Mechanism**: Before sending updates to the server, the client clips gradients (to limit impact of one sample) and adds Gaussian noise. This is **DP-SGD**.

### 3. Security (TLS/SSL)
**What it does:** Encrypts communication so no one can intercept model weights in transit.
**How:**
- **Certificates**: We generate a self-signed Root CA and Server Certificate.
- **Handshake**: The Client uses the Root CA to verify the Server's identity before connecting via secure gRPC.

### 4. Deployment
**What it does:** Runs the system in a portable, reproducible environment.
**How:**
- **Docker**: Packages the code and dependencies into a single image.
- **Docker Compose**: Spins up a local network with 1 Server and 2 isolated Clients.

---

Prerequisites: Python 3.10+, Docker (optional).

```bash
# Clone repository (if applicable)
# git clone <repo-url>
# cd Federated-Medical-Image-Classification-System-FMICS-

# Install dependencies
pip install -r requirements.txt
```

## 2. Phase I & II: Simulation (Development & Privacy Verification)
Run the federated learning simulation locally with Virtual Clients. This runs a 5-round simulation with Differential Privacy (DP-SGD) enabled.

```bash
# Run simulation
python -m simulation.run_simulation
```
*Check logs for training rounds and DP privacy budget warnings.*

## 3. Phase III: Docker Deployment
Deploy the Server and Clients as separate containers.

```bash
# Start Server and 2 Clients
docker-compose up --build
```
*This uses `docker-compose.yml` to orchestrate the swarm locally.*

### Option B: Kubernetes Cluster
Deploy to a K8s cluster using the provided manifests.

```bash
# Apply Server and Client deployments
kubectl apply -f k8s/deployment.yaml
```
*Note: Ensure your `kubectl` is configured and the docker image `fmics:latest` is available to the cluster (or push to a registry).*

### Option C: Render.com
Deploy using the Blueprint.

1.  Push this repository to GitHub/GitLab.
2.  Login to [RenderDashboard](https://dashboard.render.com/).
3.  Click **New +** -> **Blueprint**.
4.  Connect your repository.
5.  Render will auto-detect `render.yaml` and deploy the Server, Clients, and API.

## 4. Phase IV: Operationalization

### Inference API
Start the REST API to serve predictions using the trained model architecture.

```bash
# Start API server
uvicorn inference.api:app --host 0.0.0.0 --port 8000 --reload
```

### Test Prediction
Send an image to the API (PowerShell example):
```powershell
$uri = "http://localhost:8000/predict"
$filePath = "path/to/test_image.png"
$form = @{
    file = Get-Item -Path $filePath
}
Invoke-RestMethod -Uri $uri -Method Post -Form $form
```

### Monitoring
- **Prometheus**: Config available at `monitoring/prometheus.yml`.
