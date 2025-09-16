import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc, \
    classification_report
import pickle
import json
import logging
from datetime import datetime
import os

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f'logs/training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'),
        logging.StreamHandler()
    ]
)

# Create directories if they don't exist
os.makedirs('metrics', exist_ok=True)
os.makedirs('plots', exist_ok=True)
os.makedirs('logs', exist_ok=True)

# 1. LOAD DATA
# Download dataset directly from a reliable source (UCI or Kaggle).
# Here we use a direct URL hosting the heart.csv data (303 rows, 14 columns including target).
data_url = "http://storage.googleapis.com/download.tensorflow.org/data/heart.csv"
df = pd.read_csv(data_url)

# (Optionally enforce numeric types—should already be ints/floats)
df.dropna(inplace=True)

# 2. Map the string labels in 'thal' to integers:
#    (adjust the keys to match exactly what appears in your CSV)
df['thal'] = df['thal'].map({
    'normal':     1,
    'fixed':      2,
    'reversible': 3
})

# 3. Convert *only* the truly numeric columns:
numeric_cols = [
    'age','sex','cp','trestbps','chol','fbs',
    'restecg','thalach','exang','oldpeak','slope','ca'
]
df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric)


# Quick data inspection
print("Data shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.head(5))  # preview first 5 rows

# Check for missing values
print("Missing values per column:\n", df.isnull().sum())

# If there were missing values (e.g., in 'thal' or 'ca'), we could drop or impute them.
# In this dataset, missing values are already handled (none shown above), so we proceed.

# 2. FEATURE/ TARGET SEPARATION
# Assuming the CSV has a column "target" for the label (0/1).
X = df.drop('target', axis=1)
y = df['target']

# (Optional) Examine class distribution
print("Class distribution (value counts of target):\n", y.value_counts())

# 3. DEFINE PREPROCESSING
# Identify categorical and numeric feature columns
categorical_features = ['cp', 'restecg', 'slope', 'thal']  # multi-valued categorical features
numeric_features = ['age', 'sex', 'trestbps', 'chol', 'fbs', 'thalach', 'exang', 'oldpeak', 'ca']
# Note: 'sex', 'fbs', 'exang' are binary but we'll treat them as numeric (0/1) for scaling.
# 'ca' (number of vessels) is numeric discrete. 'oldpeak' is continuous numeric.

# Create column transformer: scale numeric features, one-hot encode categorical features
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ]
)

# 4. SET UP MODELS
# Define the four classifiers with fixed random_state for reproducibility where applicable
models = {
    "Logistic Regression": LogisticRegression(solver='lbfgs', max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5, n_jobs=1)  # Modified KNN parameters
}

# 5. TRAIN/TEST SPLIT
# Split data into train and test sets (e.g., 80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
print(f"Train size: {X_train.shape[0]} samples, Test size: {X_test.shape[0]} samples")

# 6. TRAINING AND EVALUATION LOOP
# We will train each model, evaluate on the test set, and also do cross-validation on the training set.
results = {}  # to store evaluation metrics for each model
for name, model in models.items():
    try:
        # Create a pipeline for each model to ensure consistent preprocessing
        clf_pipeline = Pipeline(steps=[
            ('preprocess', preprocessor),
            ('classifier', model)
        ])
        # Train (fit) the pipeline on the training data
        clf_pipeline.fit(X_train, y_train)

        # Predict on test set
        y_pred = clf_pipeline.predict(X_test)

        # Calculate evaluation metrics on test set
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        # Store the metrics
        results[name] = {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}

        # Print classification report for detailed class-wise metrics
        print(f"\n{name} Classification Report:")
        print(classification_report(y_test, y_pred, digits=4))

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        print(f"{name} Confusion Matrix:\n", cm)

        # Compute ROC curve and AUC
        if hasattr(clf_pipeline.named_steps['classifier'], "predict_proba"):
            y_proba = clf_pipeline.predict_proba(X_test)[:, 1]  # probability of class 1
        else:
            # Some classifiers (like KNN or Logistic with default settings) have predict_proba.
            # If not (just in case), we use decision_function or skip.
            try:
                y_proba = clf_pipeline.named_steps['classifier'].decision_function(X_test)
            except:
                y_proba = None
        if y_proba is not None:
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            roc_auc = auc(fpr, tpr)
            # Plot ROC curve for this model
            plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.2f})")
    except Exception as e:
        print(f"Error in {name} model: {str(e)}")
        continue

# After loop: print summary of test set metrics for each model
print("\nTest Set Performance:")
for name, mets in results.items():
    print(
        f"{name}: Accuracy={mets['accuracy']:.3f}, Precision={mets['precision']:.3f}, Recall={mets['recall']:.3f}, F1={mets['f1']:.3f}")

# Finalize ROC curve plot
plt.plot([0, 1], [0, 1], 'k--')  # diagonal line
plt.title("ROC Curve (Test Set)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.show()

# 7. CROSS-VALIDATION EVALUATION
# Perform 5-fold cross-validation on the training set for each model to get average metrics
print("\nCross-Validation (5-fold) on Training Set:")
for name, model in models.items():
    clf_pipeline = Pipeline(steps=[
        ('preprocess', preprocessor),
        ('classifier', model)
    ])
    # Define scoring metrics for cross-validation
    scoring = ['accuracy', 'precision', 'recall', 'f1']
    cv_scores = cross_validate(clf_pipeline, X_train, y_train, cv=5, scoring=scoring)
    print(f"{name}: "
          f"CV Accuracy={cv_scores['test_accuracy'].mean():.3f} (+/- {cv_scores['test_accuracy'].std():.3f}), "
          f"Precision={cv_scores['test_precision'].mean():.3f}, "
          f"Recall={cv_scores['test_recall'].mean():.3f}, "
          f"F1={cv_scores['test_f1'].mean():.3f}")

# 8. MODEL SELECTION
# Determine the best model based on test F1-score (or another criterion)
best_model_name = None
best_f1 = 0
for name, mets in results.items():
    if mets['f1'] > best_f1:
        best_f1 = mets['f1']
        best_model_name = name
print(f"\nBest model by test F1-score: {best_model_name} (F1 = {best_f1:.3f})")

# Get the corresponding best model instance
best_model = models[best_model_name]
# Retrain best model on the entire training set (with pipeline)
best_pipeline = Pipeline(steps=[
    ('preprocess', preprocessor),
    ('classifier', best_model)
])
best_pipeline.fit(X_train, y_train)

# 9. FEATURE IMPORTANCE (for tree-based models like Random Forest or Decision Tree)
if hasattr(best_model, "feature_importances_"):
    # Get feature names after preprocessing
    # The preprocessor output features: scaled numeric features + one-hot cat features
    feature_names = []
    # numeric features (after scaler, names unchanged)
    feature_names.extend(numeric_features)
    # categorical features (after OneHotEncoder)
    # Get categories from the one-hot encoder
    ohe = best_pipeline.named_steps['preprocess'].named_transformers_['cat']
    cat_cols = ohe.get_feature_names_out(categorical_features)
    feature_names.extend(cat_cols)
    feature_names = [str(fn) for fn in feature_names]
    # Retrieve importances
    importances = best_model.feature_importances_
    # If the lengths match, proceed to display importances
    if len(importances) == len(feature_names):
        # Pair each feature with its importance
        feat_imp = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
        print("\nFeature importances from best model:")
        for feat, imp in feat_imp:
            print(f"{feat}: {imp:.4f}")
        # Plot feature importance bar chart (top 10 for brevity)
        top_feats = feat_imp[:10]
        names = [f[0] for f in top_feats]
        vals = [f[1] for f in top_feats]
        plt.figure(figsize=(8, 5))
        plt.barh(names, vals)
        plt.gca().invert_yaxis()
        plt.xlabel("Importance")
        plt.title(f"Feature Importance ({best_model_name})")
        plt.show()

# After the model evaluation loop, add:
# Save metrics to JSON
metrics_file = f'metrics/model_metrics_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
with open(metrics_file, 'w') as f:
    json.dump(results, f, indent=4)
logging.info(f"Saved metrics to {metrics_file}")

# Save ROC curves
plt.figure(figsize=(10, 8))
for name, model in models.items():
    clf_pipeline = Pipeline(steps=[
        ('preprocess', preprocessor),
        ('classifier', model)
    ])
    clf_pipeline.fit(X_train, y_train)
    y_proba = clf_pipeline.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.2f})")

plt.plot([0, 1], [0, 1], 'k--')
plt.title("ROC Curves for All Models")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.savefig(f'plots/roc_curves_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png')
plt.close()

# Create interactive ROC curve using Plotly
fig = go.Figure()
for name, model in models.items():
    clf_pipeline = Pipeline(steps=[
        ('preprocess', preprocessor),
        ('classifier', model)
    ])
    clf_pipeline.fit(X_train, y_train)
    y_proba = clf_pipeline.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    fig.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{name} (AUC = {roc_auc:.2f})"))

fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Random", line=dict(dash='dash')))
fig.update_layout(
    title="Interactive ROC Curves",
    xaxis_title="False Positive Rate",
    yaxis_title="True Positive Rate",
    hovermode="x unified"
)
fig.write_html(f'plots/interactive_roc_{datetime.now().strftime("%Y%m%d_%H%M%S")}.html')

# Save feature importance plot
if hasattr(best_model, "feature_importances_"):
    feature_names = []
    feature_names.extend(numeric_features)
    ohe = best_pipeline.named_steps['preprocess'].named_transformers_['cat']
    cat_cols = ohe.get_feature_names_out(categorical_features)
    feature_names.extend(cat_cols)
    feature_names = [str(fn) for fn in feature_names]
    
    importances = best_model.feature_importances_
    if len(importances) == len(feature_names):
        feat_imp = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
        
        # Static plot
        plt.figure(figsize=(10, 6))
        top_feats = feat_imp[:10]
        names = [f[0] for f in top_feats]
        vals = [f[1] for f in top_feats]
        plt.barh(names, vals)
        plt.gca().invert_yaxis()
        plt.xlabel("Importance")
        plt.title(f"Feature Importance ({best_model_name})")
        plt.tight_layout()
        plt.savefig(f'plots/feature_importance_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png')
        plt.close()
        
        # Interactive plot
        fig = px.bar(
            x=[f[1] for f in feat_imp[:10]],
            y=[f[0] for f in feat_imp[:10]],
            orientation='h',
            title=f"Interactive Feature Importance ({best_model_name})",
            labels={'x': 'Importance', 'y': 'Feature'}
        )
        fig.write_html(f'plots/interactive_feature_importance_{datetime.now().strftime("%Y%m%d_%H%M%S")}.html')

logging.info("Training and evaluation completed successfully")

# 10. SAVE BEST MODEL
# Save the best model pipeline to a pickle file for deployment
model_filename = "heart_disease_best_model.pkl"
with open(model_filename, 'wb') as file:
    pickle.dump(best_pipeline, file)

print(f"\nSaved the best model pipeline ({best_model_name}) to {model_filename}")