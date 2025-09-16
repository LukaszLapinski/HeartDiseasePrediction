# Heart Disease Prediction

A comprehensive machine learning system for predicting heart disease risk using multiple classification algorithms. This project implements and compares various ML models to provide accurate heart disease predictions based on clinical parameters.

## Features

- Multiple ML Models: Logistic Regression, Decision Tree, Random Forest, K-Nearest Neighbors
- Advanced Preprocessing: Feature scaling, categorical encoding, and data validation
- Comprehensive Evaluation: Accuracy, precision, recall, F1-score, ROC curves
- Visualization Tools: Interactive plots using Plotly and Matplotlib
- Model Persistence: Saves best performing models for deployment
- Logging System: Detailed training and evaluation logs
- Cross-Validation: Robust model validation using k-fold cross-validation

## Project Structure

```
Heart Disease Prediction/
├── main.py                      # Main training and evaluation script
├── heart_disease_predict.py     # Prediction script for new data
├── heart_disease_best_model.pkl # Best performing trained model
├── requirements.txt             # Python dependencies
├── plots/                       # Generated visualization plots
├── metrics/                     # Performance metrics and results
├── logs/                        # Training and evaluation logs
└── LukaszLapinskiDataMiningReport.pdf  # Detailed project report
```

## Installation

### Prerequisites

- Python 3.8+
- Required Python packages:
  ```bash
  pip install scikit-learn pandas numpy matplotlib plotly
  ```

### Setup

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd "Heart Disease Prediction"
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Training and Evaluation

Run the complete training and evaluation pipeline:
```bash
python main.py
```

This will:
- Load and preprocess the heart disease dataset
- Train multiple ML models
- Perform cross-validation
- Generate performance metrics
- Create visualization plots
- Save the best performing model

### Making Predictions

Use the trained model to predict heart disease risk:
```bash
python heart_disease_predict.py
```

## Model Architecture

The system implements and compares four different classification algorithms:

### 1. Logistic Regression
- Solver: LBFGS
- Max Iterations: 1000
- Random State: 42

### 2. Decision Tree
- Random State: 42
- Default hyperparameters

### 3. Random Forest
- Random State: 42
- Default hyperparameters

### 4. K-Nearest Neighbors
- Random State: 42
- Default hyperparameters

## Data Preprocessing

### Feature Engineering
- Numeric Features: Standard scaling (age, sex, trestbps, chol, fbs, thalach, exang, oldpeak, ca)
- Categorical Features: One-hot encoding (cp, restecg, slope, thal)
- Data Validation: Missing value handling and type conversion

### Dataset Information
- Source: UCI Heart Disease Dataset
- Features: 13 clinical parameters
- Target: Binary classification (0: No disease, 1: Disease present)
- Dataset Size: 303 samples

## Performance Metrics

The system evaluates models using:
- Accuracy Score: Overall prediction accuracy
- Precision: True positive rate among positive predictions
- Recall: True positive rate among actual positives
- F1-Score: Harmonic mean of precision and recall
- ROC Curves: Receiver Operating Characteristic analysis
- Confusion Matrix: Detailed classification results

## Visualization

Interactive and static plots including:
- ROC curves for all models
- Performance comparison charts
- Feature importance analysis
- Training progress visualization

## Configuration

- Modify `main.py` to adjust model parameters
- Change preprocessing steps in the data pipeline
- Adjust cross-validation settings
- Customize visualization options

## Output Files

- Model Files: Best performing model saved as `.pkl`
- Plots: Generated visualizations in `plots/` directory
- Metrics: Performance results in `metrics/` directory
- Logs: Detailed training logs with timestamps

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## Contact

For questions or support, please refer to the project documentation or create an issue in the repository.

---

Note: This project is designed for educational and research purposes. The predictions should not be used as medical advice. Always consult healthcare professionals for medical decisions. 