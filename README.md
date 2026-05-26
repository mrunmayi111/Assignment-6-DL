# Chest X-ray Pneumonia Deep Learning Trainer

Complete full-stack web application to train, compare, and visualize Deep Learning models on the Chest X-ray Pneumonia dataset.

## Tech Stack

- Frontend: React + Recharts
- Backend: Flask REST API
- ML: TensorFlow / Keras
- Visualization: Matplotlib + Seaborn (+ Plotly dependency available)
- Dataset: KaggleHub
- Model persistence: `.h5`

## Project Structure

```text
backend/
  app.py
  config.py
  routes/
  training/
  models/
  utils/
  results/
  plots/
frontend/
  src/
    components/
    pages/
    services/
```

## Features Implemented

### 1) Main Dashboard
- Dedicated sections/pages for CNN, DNN, and Transfer Learning
- Per-section training trigger and live async progress polling
- Results browser for saved model outputs and plots

### 2) CNN Experiments
- Custom CNN architecture
- Experiments:
  - Adam LR 0.1 -> `cnn_adam_0.1.h5`
  - Adam LR 0.01 -> `cnn_adam_0.01.h5`
  - With augmentation -> `cnn_augmented.h5`
  - Without augmentation -> `cnn_normal.h5`
- Visualizations:
  - Accuracy/Loss curves
  - Confusion matrix
  - ROC curve
  - Sample predictions (correct vs incorrect)

### 3) DNN Experiments
- Dense network architecture
- Optimizers: SGD, RMSprop, Adam
- LR: 0.01
- Batch sizes: 24, 32
- All combinations trained and saved as:
  - `dnn_sgd_bs24.h5`, `dnn_sgd_bs32.h5`
  - `dnn_rmsprop_bs24.h5`, `dnn_rmsprop_bs32.h5`
  - `dnn_adam_bs24.h5`, `dnn_adam_bs32.h5`
- Visualizations/metrics:
  - Accuracy/Loss curves
  - Optimizer comparison bar chart
  - Precision, Recall, F1-score in JSON + UI cards

### 4) Transfer Learning
- Pretrained models:
  - VGG16 -> `vgg16_model.h5`
  - ResNet50 -> `resnet50_model.h5`
  - MobileNetV2 -> `mobilenet_model.h5`
- Workflow:
  - Freeze backbone layers
  - Add custom classification head
  - Fine-tune last layers
- Visualizations:
  - Accuracy/Loss curves
  - Model comparison chart
  - Grad-CAM heatmap
  - Feature map visualization

### 5) Backend APIs
- `POST /train/cnn`
- `POST /train/dnn`
- `POST /train/transfer`
- `GET /results/<model_name>`
- `GET /results`
- `GET /jobs/<job_id>` (progress polling)
- `GET /plots/<plot_name>`
- `GET /health`

Training runs asynchronously using background threads.

### 6) Extra Engineering Features
- Modular training pipelines and reusable helpers
- Centralized config in `backend/config.py`
- Logging in `backend/logs/training.log`
- GPU detection/memory-growth config when available
- JSON metrics persistence in `backend/results/`

## Setup Instructions

## 1. Backend

From repository root:

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows PowerShell
pip install -r requirements.txt
```

Run backend:

```bash
cd backend
python app.py
```

Backend runs at: `http://localhost:5000`

## 2. Frontend

In a new terminal:

```bash
cd frontend
npm install
npm start
```

Frontend runs at: `http://localhost:3000`

## Notes

- First training run downloads dataset via:
  ```python
  import kagglehub
  path = kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")
  ```
- Training is resource-heavy; adjust epochs/batch sizes in `backend/config.py` for faster iteration.
- Generated outputs:
  - Models -> `backend/models/*.h5`
  - Metrics -> `backend/results/*.json`
  - Plots -> `backend/plots/*.png`
