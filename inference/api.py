from fastapi import FastAPI, UploadFile, File
from PIL import Image
import torch
import torch.nn as nn
import io
import sys
import os

# Add parent directory to path to import client.model
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from client.model import SimpleCNN
import torchvision.transforms as transforms

app = FastAPI(title="FMICS Inference API")

# Global model variable
model = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@app.on_event("startup")
async def load_model():
    global model
    model = SimpleCNN().to(device)
    # In a real scenario, we would load the aggregated weights from the server
    # model.load_state_dict(torch.load("path/to/global_model.pth"))
    model.eval()
    print("Model loaded (initialized with random weights for demo)")

def transform_image(image_bytes):
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[.5], std=[.5])
    ])
    image = Image.open(io.BytesIO(image_bytes))
    return transform(image).unsqueeze(0).to(device)

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    img_bytes = await file.read()
    tensor = transform_image(img_bytes)
    
    with torch.no_grad():
        outputs = model(tensor)
        _, predicted = torch.max(outputs, 1)
        probs = torch.nn.functional.softmax(outputs, dim=1)
    
    class_names = ["Normal", "Pneumonia"]
    return {
        "class_id": int(predicted.item()),
        "class_name": class_names[predicted.item()],
        "probability": float(probs[0][predicted.item()])
    }

@app.get("/health")
def health():
    return {"status": "healthy"}
