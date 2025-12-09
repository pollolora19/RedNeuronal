# Advanced Time Series Forecasting System 🚀

A sophisticated deep learning system for financial time series prediction using hybrid LSTM/GRU architecture with advanced preprocessing, feature engineering, and comprehensive visualization capabilities.

## 🎯 Project Overview

This project implements a production-ready time series forecasting pipeline that combines:
- **Hybrid LSTM/GRU** neural networks for temporal pattern recognition
- **Geometric Brownian Motion** synthetic data generation
- **Robust scaling** and feature engineering
- **Advanced callbacks** (EarlyStopping, LR scheduling, ModelCheckpoint)
- **Comprehensive visualizations** for training analysis and model interpretation

---

## 📁 Project Structure

```
RED-NEURONAL-main/
├── main.py                          # Main orchestration script with CLI
├── config.yaml                      # Configuration file for hyperparameters
├── requirements.txt                 # Python dependencies
├── README.md                        # Project documentation
│
├── src/
│   ├── data/
│   │   ├── api_client.py           # DataFetcher - API client with caching
│   │   ├── preprocess.py           # DataTransformer - Advanced preprocessing
│   │   └── loader.py               # DatasetBuilder - Dataset preparation
│   │
│   ├── model/
│   │   ├── neural_net.py           # Model architectures (LSTM/GRU/Hybrid)
│   │   ├── train.py                # ModelTrainer - Training with callbacks
│   │   └── predict.py              # ForecastPredictor - Prediction utilities
│   │
│   └── visualization/
│       ├── plot_training.py        # Training metrics visualization
│       ├── plot_architecture.py    # Model architecture diagrams
│       └── plot_activations.py     # Neural activation analysis
│
├── tests/
│   ├── test_preprocess.py          # Data preprocessing tests
│   ├── test_api_client.py          # API client tests (mocked)
│   ├── test_model_training.py      # Model training tests
│   └── test_integration.py         # End-to-end integration tests
│
├── diagrams/
│   ├── diagrama_arquitectura.puml  # System architecture (PlantUML)
│   ├── diagrama_clases.puml        # Class diagram
│   └── diagrama_flujo.puml         # Process flow diagram
│
├── models/
│   ├── checkpoints/                # Best model checkpoints
│   └── final_forecaster.h5         # Final trained model
│
├── outputs/
│   ├── model_architecture.png      # Model structure visualization
│   └── training_metrics.png        # Training performance plots
│
└── logs/
    └── training_*.log              # Training logs with timestamps
```

---

## 🔧 Installation

### Prerequisites
- Python 3.9+
- pip or conda

### Setup

```bash
# Clone the repository
git clone <repository-url>
cd RED-NEURONAL-main

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Optional: Install Graphviz for model visualization
# Ubuntu/Debian: sudo apt-get install graphviz
# macOS: brew install graphviz
# Windows: Download from https://graphviz.org/download/
```

---

## 🚀 Usage

### Quick Start

```bash
# Run with default settings
python main.py

# Quick mode (reduced epochs for testing)
python main.py --quick-mode

# Custom configuration
python main.py --window-size 50 --epochs 150 --batch-size 128 --architecture lstm
```

### Command Line Arguments

```bash
python main.py --help
```

**Data Parameters:**
- `--window-size`: Lookback period (default: 40)
- `--num-days`: Historical data length (default: 1200)
- `--val-ratio`: Validation split (default: 0.15)
- `--test-ratio`: Test split (default: 0.15)
- `--scaler`: Normalization method - 'standard' or 'robust' (default: robust)
- `--add-features`: Enable feature engineering

**Model Parameters:**
- `--architecture`: Network type - 'hybrid', 'lstm', 'gru', 'dense' (default: hybrid)
- `--bidirectional`: Use bidirectional layers

**Training Parameters:**
- `--epochs`: Maximum training epochs (default: 100)
- `--batch-size`: Training batch size (default: 64)
- `--use-callbacks`: Enable callbacks (EarlyStopping, etc.)
- `--tensorboard`: Enable TensorBoard logging

**Execution Modes:**
- `--skip-training`: Load existing model without training
- `--model-path`: Path to saved model
- `--quick-mode`: Fast execution for testing

### Configuration File

Edit `config.yaml` to customize all hyperparameters:

```yaml
model:
  architecture: "hybrid"
  use_bidirectional: true
  
training:
  epochs: 100
  batch_size: 64
  callbacks:
    early_stopping:
      enabled: true
      patience: 15
```

---

## 🧠 Model Architecture

### Hybrid LSTM/GRU Architecture (Default)

```
Input (40 timesteps, 44 features)
    ↓
Bidirectional LSTM (96 units, return_sequences=True, L2=0.001)
    ↓
Batch Normalization
    ↓
Dropout (35%)
    ↓
GRU (64 units, return_sequences=False, L2=0.001)
    ↓
Batch Normalization
    ↓
Dropout (25%)
    ↓
Dense (48 units, ReLU, L2=0.001)
    ↓
Dropout (20%)
    ↓
Dense (24 units, ReLU)
    ↓
Output (1 unit, Linear) - Prediction
```

**Key Features:**
- ✅ **Bidirectional LSTM**: Captures forward and backward temporal dependencies
- ✅ **GRU Layer**: Efficient sequential processing with fewer parameters
- ✅ **Batch Normalization**: Stabilizes training and accelerates convergence
- ✅ **Progressive Dropout**: Reduces overfitting (35% → 25% → 20%)
- ✅ **L2 Regularization**: Prevents weight explosion
- ✅ **Huber Loss**: Robust to outliers compared to MSE

### Alternative Architectures

**Pure LSTM:**
```bash
python main.py --architecture lstm
```

**Pure GRU:**
```bash
python main.py --architecture gru
```

**Dense (MLP):**
```bash
python main.py --architecture dense
```

---

## 📊 Features

### Data Processing
- **Robust Scaling**: Less sensitive to outliers than MinMaxScaler
- **Feature Engineering**: 
  - Moving averages (5-period, 10-period)
  - Volatility (rolling standard deviation)
  - Momentum (rate of change)
- **Geometric Brownian Motion**: Realistic synthetic financial data
- **Temporal Split**: Maintains time series order (no shuffling)

### Training Enhancements
- **EarlyStopping**: Stops training when validation loss plateaus (patience=15)
- **ModelCheckpoint**: Saves best model based on validation loss
- **ReduceLROnPlateau**: Reduces learning rate when stuck (factor=0.5, patience=7)
- **TensorBoard**: Real-time training monitoring (optional)

### Prediction Capabilities
- **Single-step**: Predict next value
- **Multi-step**: Recursive forecasting (configurable horizon)
- **Batch prediction**: Efficient processing of multiple sequences
- **Confidence intervals**: Uncertainty quantification (planned)

### Visualizations
- **Training Dashboard**: Loss, MAE, MSE, overfitting analysis
- **Architecture Diagrams**: Model structure and complexity
- **Activation Maps**: Layer-wise neuron activations
- **Dead Neuron Analysis**: Identify inactive neurons

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test modules
pytest tests/test_preprocess.py -v
pytest tests/test_integration.py -v
```

**Test Coverage:**
- ✅ Data preprocessing and scaling
- ✅ API client (mocked HTTP requests)
- ✅ Model training and convergence
- ✅ End-to-end pipeline integration

---

## 📈 Performance Metrics

The system tracks multiple metrics:

- **MAE** (Mean Absolute Error): Average prediction error
- **MSE** (Mean Squared Error): Penalizes large errors
- **RMSE** (Root Mean Squared Error): Same units as target
- **MAPE** (Mean Absolute Percentage Error): Relative error percentage
- **Huber Loss**: Robust loss function combining MSE and MAE

---

## 🎨 Design Decisions

### Why Hybrid LSTM/GRU?
- **LSTM**: Excellent at learning long-term dependencies
- **GRU**: Faster training, fewer parameters, good for recent patterns
- **Combination**: Leverages strengths of both architectures

### Why Robust Scaler?
- Less sensitive to outliers than MinMaxScaler/StandardScaler
- Better for financial data with occasional extreme values
- Maintains relative relationships in data

### Why Huber Loss?
- Combines benefits of MSE (smooth gradients) and MAE (robustness)
- Less sensitive to outliers than pure MSE
- Better convergence than pure MAE

### Why Temporal Split?
- Prevents data leakage in time series
- Maintains chronological order
- Realistic evaluation (future data unseen during training)

---

---

## 📚 Key Classes

### DataFetcher (`src/data/api_client.py`)
Handles data retrieval with retry logic, caching, and synthetic data generation.

```python
from src.data.api_client import DataFetcher

fetcher = DataFetcher(base_currency="USD", target_currency="EUR")
historical_data = fetcher.fetch_historical_series(num_days=1000, volatility=0.012)
```

### DataTransformer (`src/data/preprocess.py`)
Advanced preprocessing with multiple scaling strategies and feature engineering.

```python
from src.data.preprocess import DataTransformer

transformer = DataTransformer(window_size=40, scaler_type='robust', add_features=True)
scaled_data = transformer.fit_and_scale(raw_data)
X, y = transformer.build_sequences(scaled_data, stride=1)
```

### DatasetBuilder (`src/data/loader.py`)
Complete dataset preparation with train/val/test splits.

```python
from src.data.loader import DatasetBuilder

builder = DatasetBuilder(window_size=40, val_ratio=0.15, test_ratio=0.15)
(X_train, y_train), (X_val, y_val), (X_test, y_test), transformer = builder.prepare_dataset()
```

### ModelTrainer (`src/model/train.py`)
Training orchestration with advanced callbacks and logging.

```python
from src.model.train import ModelTrainer

trainer = ModelTrainer(model, model_name="forecaster")
history = trainer.train_model(X_train, y_train, X_val, y_val, 
                              epochs=100, batch_size=64, use_callbacks=True)
```

### ForecastPredictor (`src/model/predict.py`)
Prediction utilities with multi-step forecasting and evaluation.

```python
from src.model.predict import ForecastPredictor

predictor = ForecastPredictor(model=model)
next_value = predictor.predict_single(last_sequence, transformer)
future_forecast = predictor.predict_multi_step(last_sequence, num_steps=10, transformer)
```

---

## 🔮 Example Workflow

```python
# 1. Prepare data
from src.data.loader import DatasetBuilder

builder = DatasetBuilder(window_size=40, add_features=True)
(X_train, y_train), (X_val, y_val), (X_test, y_test), transformer = builder.prepare_dataset()

# 2. Build model
from src.model.neural_net import create_lstm_model

model = create_lstm_model(input_shape=(40, 1), architecture='hybrid', use_bidirectional=True)

# 3. Train with callbacks
from src.model.train import ModelTrainer

trainer = ModelTrainer(model, model_name="my_forecaster")
history = trainer.train_model(X_train, y_train, X_val, y_val, 
                              epochs=100, batch_size=64, use_callbacks=True)

# 4. Evaluate
metrics, y_pred, y_true = predictor.evaluate_predictions(X_test, y_test, transformer)
print(f"Test MAE: {metrics['mae']:.4f}")

# 5. Make predictions
from src.model.predict import ForecastPredictor

predictor = ForecastPredictor(model=model)
future_values = predictor.predict_multi_step(X_test[-1], num_steps=10, transformer)
```

---

## 🛠️ Troubleshooting

### Import Errors
```bash
# Ensure src is in Python path
export PYTHONPATH="${PYTHONPATH}:$(pwd)"  # Linux/Mac
set PYTHONPATH=%PYTHONPATH%;%CD%           # Windows
```

### Graphviz Not Found
```bash
# Ubuntu/Debian
sudo apt-get install graphviz

# macOS
brew install graphviz

# Windows
# Download from https://graphviz.org/download/
```

### Out of Memory
```bash
# Reduce batch size
python main.py --batch-size 32

# Reduce window size
python main.py --window-size 30

# Reduce data
python main.py --num-days 600
```

### Slow Training
```bash
# Check GPU availability
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"

# Use quick mode for testing
python main.py --quick-mode
```

---

## 📊 Results Interpretation

### Good Model Indicators
- ✅ Validation loss close to training loss (ratio ~1.0-1.2)
- ✅ Smooth loss curves without erratic jumps
- ✅ MAE decreasing over epochs
- ✅ Test MAPE < 5% for financial data

### Overfitting Signs
- ⚠️ Val/Train loss ratio > 1.5
- ⚠️ Training loss continues decreasing while validation increases
- ⚠️ Large gap between training and validation metrics

### Underfitting Signs
- ⚠️ Both training and validation losses remain high
- ⚠️ Loss plateaus early in training
- ⚠️ Model predictions show little variation

---

## 🚀 Advanced Usage

### Hyperparameter Tuning with Optuna (Coming Soon)
```python
import optuna
from src.model.neural_net import create_lstm_model

def objective(trial):
    window_size = trial.suggest_int('window_size', 20, 60)
    batch_size = trial.suggest_categorical('batch_size', [32, 64, 128])
    # ... train model and return validation loss
    return val_loss

study = optuna.create_study(direction='minimize')
study.optimize(objective, n_trials=50)
```

### Custom Loss Functions
```python
import tensorflow as tf

def custom_weighted_mse(y_true, y_pred):
    # Give more weight to recent predictions
    weights = tf.range(1.0, tf.cast(tf.shape(y_true)[0], tf.float32) + 1.0)
    return tf.reduce_mean(weights * tf.square(y_true - y_pred))

model.compile(optimizer='adam', loss=custom_weighted_mse, metrics=['mae'])
```

---

## 📖 References

### Papers & Resources
- [Long Short-Term Memory (LSTM)](https://www.bioinf.jku.at/publications/older/2604.pdf)
- [Empirical Evaluation of Gated Recurrent Neural Networks](https://arxiv.org/abs/1412.3555)
- [Dropout: A Simple Way to Prevent Neural Networks from Overfitting](https://jmlr.org/papers/v15/srivastava14a.html)
- [Batch Normalization: Accelerating Deep Network Training](https://arxiv.org/abs/1502.03167)

### Libraries
- [TensorFlow](https://www.tensorflow.org/)
- [Keras](https://keras.io/)
- [scikit-learn](https://scikit-learn.org/)

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Code Style
- Follow PEP 8 guidelines
- Add docstrings to all functions/classes
- Include type hints where appropriate
- Write tests for new features

---

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## 👤 Author

**[Your Name]**
- GitHub: [@yourusername](https://github.com/yourusername)
- Email: your.email@example.com

---

## 🙏 Acknowledgments

- TensorFlow team for the excellent deep learning framework
- scikit-learn contributors for preprocessing tools
- The open-source community for inspiration and support

---

## 📅 Changelog

### Version 2.0.0 (December 2025)
- 🎉 Complete architecture overhaul to LSTM/GRU hybrid
- ✨ Added feature engineering and advanced preprocessing
- 📊 Comprehensive visualization suite
- 🔧 Command-line interface with argparse
- 📝 YAML configuration file support
- 🧪 Enhanced testing suite with better coverage
- 📚 Extensive documentation updates

### Version 1.0.0
- Initial release with Dense architecture
- Basic preprocessing and training
- Simple visualizations

---

**⭐ If you found this project helpful, please consider giving it a star!**

```
Made with ❤️ and TensorFlow
```


Para renderizar: [PlantUML Online](https://www.plantuml.com/plantuml/uml/)

## Salida Esperada

```
==================================================
SISTEMA DE RED NEURONAL PARA PREDICCIÓN
==================================================

[1] Cargando datos...
    Datos de entrenamiento: (776, 30)
    Datos de prueba: (194, 30)

[2] Construyendo modelo...
[3] Entrenando modelo...
[4] Visualizando entrenamiento...
[5] Visualizando activaciones...
[6] Realizando predicción...
    Predicción del siguiente valor: 1.1234

==================================================
PROCESO COMPLETADO
==================================================
```
