# ================================
# Makefile for Food Vision Calories
# ================================

# 📦 Install dependencies
install:
	@pip install -r requirements.txt

# 🏋️ Train model (ensures app/ is a package)
train:
	@python -m app.models.train

# 🚀 Run FastAPI backend
run-api:
	@uvicorn app.api.main:app --host 0.0.0.0 --port 8000 --reload

# 🎨 Run Streamlit UI
run-ui:
	@python -m streamlit run app/ui/streamlit_app.py

# 📊 Launch MLflow tracking server
mlflow-ui:
	@mlflow ui --port 5000

# 🧹 Lint with Ruff (optional)
lint:
	@python -m pip install ruff && ruff check .

# 🗑️ Clean Python caches (optional)
clean:
	@find . -name "__pycache__" -type d -exec rm -rf {} +

# 🐳 Docker Compose up (API + UI)
docker-up:
	cd docker && docker compose up --build

# 🐳 Docker Compose down
docker-down:
	cd docker && docker compose down
