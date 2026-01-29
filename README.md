# Federated Medical Image Classification System (FMICS)

A privacy-preserving federated learning system for medical image classification using Flower, PyTorch, and MedMNIST.

## 1. Setup & Installation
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
