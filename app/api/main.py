from fastapi import FastAPI, UploadFile, File
from app.api.schemas import Prediction
from app.models.infer import FoodClassifier
from PIL import Image
import io

from fastapi import HTTPException
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Food Vision Calories", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)
MAX_MB = 12

clf = FoodClassifier()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=Prediction)
async def predict(file: UploadFile = File(...)):
    raw = await file.read()
    if len(raw) > MAX_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File too large (> {MAX_MB} MB)")
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file")
    out = clf.predict_pil(img)
    return Prediction(**out)
