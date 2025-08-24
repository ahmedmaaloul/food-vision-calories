# 🍽️ Food Vision Calories

> **AI-powered food recognition with calorie estimation**  
Built in a 1-day personal hackathon — trains a ResNet50 on a Food-101 subset, tracks experiments with **MLflow**, serves predictions with **FastAPI**, and provides an interactive **Streamlit** UI.  

---

## 🚀 Features
- Fine-tuned **ResNet50** classifier on Food-101 subset (10 classes).  
- Calories mapped from predicted food class → average kcal value.  
- **MLflow** integration: metrics, params, confusion matrix, artifact logging.  
- **FastAPI** backend with `/predict` endpoint.  
- **Streamlit** UI (Local mode or API mode).  
- **Docker Compose** setup to run API + UI in one command.  
- Export to **ONNX** (for lightweight deployment).  

---

## 📊 Training Results

Validation accuracy & loss over 5 epochs:

![val_acc](docs/mlflow_1.png)
![val_loss](docs/mlflow_2.png)

Final metrics & parameters:

![metrics_params](docs/mlflow_3.png)

Confusion matrix (10-class subset):

![confusion_matrix](docs/mlflow_cm.png)

---

## 🎨 UI Demo

Streamlit interface with **Local (Python)** and **FastAPI (HTTP)** modes:

![streamlit_ui](docs/streamlit_1.png)

- Drag & drop images  
- Top-K predictions with probabilities  
- Estimated calories + jogging time equivalent  
- Session history & JSON export  

---

## ⚡ Quickstart

### 1. Local (host)
```bash
# install deps
make install

# train model (saves artifacts/best.pt, logs to MLflow)
make train

# run API
make run-api

# run Streamlit UI
make run-ui

# launch MLflow tracking UI
make mlflow-ui
````

* API available at [http://localhost:8000/docs](http://localhost:8000/docs)
* UI available at [http://localhost:8501](http://localhost:8501)

### 2. Docker (recommended)

```bash
make docker-up
```

* API → [http://localhost:8000/docs](http://localhost:8000/docs)
* UI → [http://localhost:8501](http://localhost:8501)

Stop containers:

```bash
make docker-down
```

### 3. Environment variables

* `API_URL` → UI will default to this when running in HTTP mode.

  * Local: `http://localhost:8000/predict`
  * Docker Compose: `http://api:8000/predict`

---

## 📂 Project Structure

```
app/
  api/          # FastAPI backend
  models/       # training, inference, loaders
  ui/           # Streamlit frontend
artifacts/      # trained weights, ONNX, logs
data/           # calories mapping, datasets
docker/         # Dockerfiles + docker-compose
Makefile        # all commands
requirements.txt
```

---

## 🛠️ Tech Stack

* **PyTorch** – ResNet50 fine-tuning
* **MLflow** – experiment tracking
* **FastAPI** – inference API
* **Streamlit** – interactive UI
* **Docker Compose** – container orchestration
* **ONNX** – model export

---

## ⚠️ Limitations

* Calorie values are **class averages** (e.g. all pizzas get \~X kcal).
* Does not account for **portion size** or recipe variations.
* Subset training (\~3k images) → accuracy limited compared to full Food-101.

---

## 🔮 Future Work

* Add **food segmentation + volume estimation** for portion-aware calories.
* Integrate **ONNX Runtime / TensorRT** for faster inference.
* Deploy API/UI publicly (Hugging Face Spaces + Railway/Render).
* Add **CI tests** (`pytest`) and GitHub Actions.
* Explore **Core ML export** (for iOS app demo).

---

## 📜 License

MIT — feel free to fork, use, and adapt.
