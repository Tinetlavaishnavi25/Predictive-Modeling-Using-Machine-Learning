import io
import base64
import numpy as np
from flask import Flask, render_template, request, jsonify
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, roc_curve, auc
)
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')   # Non-interactive backend

app = Flask(__name__)

# -------------------------------------------------------------------
# 1. Load and prepare data (done once)
# -------------------------------------------------------------------
iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
class_names = iris.target_names

# Train/test split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -------------------------------------------------------------------
# 2. Model storage
# -------------------------------------------------------------------
models = {
    'Logistic Regression': LogisticRegression(max_iter=200, random_state=42),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
}
trained_models = {}
metrics = {}          # will hold {model_name: {accuracy, precision, recall, f1}}
best_model_name = None
best_model_obj = None

# -------------------------------------------------------------------
# 3. Helper: train all models (called once)
# -------------------------------------------------------------------
def train_all_models():
    global trained_models, metrics, best_model_name, best_model_obj
    trained_models = {}
    metrics = {}
    best_acc = -1.0

    for name, model in models.items():
        model.fit(X_train, y_train)
        trained_models[name] = model
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average='macro', zero_division=0
        )
        metrics[name] = {
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1': f1
        }

        if acc > best_acc:
            best_acc = acc
            best_model_name = name
            best_model_obj = model

    return True

# Train immediately when the app starts
train_all_models()

# -------------------------------------------------------------------
# 4. Routes
# -------------------------------------------------------------------

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/dataset')
def api_dataset():
    """Return first 10 rows + dataset stats."""
    sample_rows = X[:10].tolist()
    sample_labels = y[:10].tolist()
    # combine features + label as strings
    data_rows = []
    for i in range(10):
        row = sample_rows[i] + [class_names[sample_labels[i]]]
        data_rows.append(row)

    return jsonify({
        'status': 'ok',
        'data': data_rows,
        'stats': {
            'samples': len(X),
            'features': X.shape[1],
            'classes': len(class_names)
        }
    })

@app.route('/api/train', methods=['POST'])
def api_train():
    """Re‑train models (if needed) and return metrics."""
    train_all_models()
    metric_list = []
    for name, m in metrics.items():
        metric_list.append({
            'model': name,
            'accuracy': m['accuracy'],
            'precision': m['precision'],
            'recall': m['recall'],
            'f1': m['f1']
        })
    return jsonify({
        'status': 'ok',
        'metrics': metric_list,
        'best_model': best_model_name
    })

@app.route('/api/viz/confusion')
def api_confusion():
    """Return confusion matrix for the best model as base64 PNG."""
    if best_model_obj is None:
        return jsonify({'status': 'error', 'error': 'No model trained'})

    y_pred = best_model_obj.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.set_title(f'Confusion Matrix – {best_model_name}')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)

    # Add text annotations
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]),
                    ha='center', va='center',
                    color='white' if cm[i, j] > cm.max()/2 else 'black')

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)

    return jsonify({
        'status': 'ok',
        'image': f'data:image/png;base64,{img_base64}'
    })

@app.route('/api/viz/roc')
def api_roc():
    """Return ROC curves (One-vs-Rest) for the best model as base64 PNG."""
    if best_model_obj is None:
        return jsonify({'status': 'error', 'error': 'No model trained'})

    # Binarize the labels for ROC
    y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
    n_classes = y_test_bin.shape[1]

    # Predict probabilities
    if hasattr(best_model_obj, 'predict_proba'):
        y_score = best_model_obj.predict_proba(X_test)
    else:
        # Decision Tree does not have predict_proba? Actually it does.
        # Fallback: use decision_function if available.
        if hasattr(best_model_obj, 'decision_function'):
            y_score = best_model_obj.decision_function(X_test)
            # If binary, reshape
            if y_score.ndim == 1:
                y_score = np.vstack([-y_score, y_score]).T
        else:
            return jsonify({'status': 'error', 'error': 'Model does not support probability scores'})

    # Compute ROC curve and AUC for each class
    fpr = {}
    tpr = {}
    roc_auc = {}
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # Plot
    fig, ax = plt.subplots(figsize=(6, 5))
    colors = ['blue', 'red', 'green']
    for i, color in zip(range(n_classes), colors):
        ax.plot(fpr[i], tpr[i], color=color, lw=2,
                label=f'Class {class_names[i]} (AUC = {roc_auc[i]:.2f})')
    ax.plot([0, 1], [0, 1], 'k--', lw=1)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(f'ROC Curves – {best_model_name}')
    ax.legend(loc='lower right')
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)

    return jsonify({
        'status': 'ok',
        'image': f'data:image/png;base64,{img_base64}'
    })

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """Predict class for a single sample."""
    if best_model_obj is None:
        return jsonify({'status': 'error', 'error': 'No model trained'})

    data = request.get_json()
    if not data or 'features' not in data:
        return jsonify({'status': 'error', 'error': 'Missing features'})

    features = data['features']
    if len(features) != 4:
        return jsonify({'status': 'error', 'error': 'Expected 4 features'})

    try:
        X_input = np.array(features).reshape(1, -1)
        pred = best_model_obj.predict(X_input)[0]
        proba = best_model_obj.predict_proba(X_input)[0] if hasattr(best_model_obj, 'predict_proba') else None
        confidence = float(max(proba)) if proba is not None else 1.0
        return jsonify({
            'status': 'ok',
            'prediction': class_names[pred],
            'probability': confidence,
            'model': best_model_name
        })
    except Exception as e:
        return jsonify({'status': 'error', 'error': str(e)})

# -------------------------------------------------------------------
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)