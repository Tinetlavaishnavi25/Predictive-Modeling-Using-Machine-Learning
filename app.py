import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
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

# Set page configuration
st.set_page_config(page_title="Predictive Modeling App", layout="wide")

# Load data
@st.cache_data
def load_data():
    iris = load_iris()
    X = iris.data
    y = iris.target
    feature_names = iris.feature_names
    class_names = iris.target_names
    return X, y, feature_names, class_names

X, y, feature_names, class_names = load_data()

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train models
@st.cache_resource
def train_models():
    models = {
        'Logistic Regression': LogisticRegression(max_iter=200, random_state=42),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
    }
    
    trained_models = {}
    metrics = {}
    best_model_name = None
    best_model_obj = None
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
    
    return trained_models, metrics, best_model_name, best_model_obj

trained_models, metrics, best_model_name, best_model_obj = train_models()

# UI Starts Here
st.title("🌿 Iris Predictive Modeling App")
st.markdown("---")

# Sidebar
st.sidebar.header("Model Selection")
selected_model = st.sidebar.selectbox(
    "Choose a model:",
    list(trained_models.keys())
)

# --- Main Content ---
col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Dataset Overview")
    st.write(f"**Total Samples:** {len(X)}")
    st.write(f"**Features:** {X.shape[1]}")
    st.write(f"**Classes:** {len(class_names)}")
    
    # Show first 10 rows
    df_sample = pd.DataFrame(X[:10], columns=feature_names)
    df_sample['Target'] = [class_names[y[i]] for i in range(10)]
    st.dataframe(df_sample, use_container_width=True)

with col2:
    st.subheader("📈 Model Performance")
    
    # Show metrics for selected model
    model_metrics = metrics[selected_model]
    st.metric("Accuracy", f"{model_metrics['accuracy']:.4f}")
    st.metric("Precision", f"{model_metrics['precision']:.4f}")
    st.metric("Recall", f"{model_metrics['recall']:.4f}")
    st.metric("F1-Score", f"{model_metrics['f1']:.4f}")

st.markdown("---")

# Visualizations
st.subheader("📊 Model Visualizations")

col3, col4 = st.columns(2)

with col3:
    # Confusion Matrix for best model
    st.write(f"**Confusion Matrix - {best_model_name}**")
    y_pred_best = trained_models[best_model_name].predict(X_test)
    cm = confusion_matrix(y_test, y_pred_best)
    
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.set_title(f'Confusion Matrix – {best_model_name}')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                    color='white' if cm[i, j] > cm.max()/2 else 'black')
    
    st.pyplot(fig)
    plt.close(fig)

with col4:
    # ROC Curves for best model
    st.write(f"**ROC Curves - {best_model_name}**")
    
    y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
    n_classes = y_test_bin.shape[1]
    y_score = trained_models[best_model_name].predict_proba(X_test)
    
    fpr = {}
    tpr = {}
    roc_auc = {}
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    
    fig2, ax2 = plt.subplots(figsize=(6, 5))
    colors = ['blue', 'red', 'green']
    for i, color in zip(range(n_classes), colors):
        ax2.plot(fpr[i], tpr[i], color=color, lw=2,
                 label=f'Class {class_names[i]} (AUC = {roc_auc[i]:.2f})')
    ax2.plot([0, 1], [0, 1], 'k--', lw=1)
    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.05])
    ax2.set_xlabel('False Positive Rate')
    ax2.set_ylabel('True Positive Rate')
    ax2.set_title(f'ROC Curves – {best_model_name}')
    ax2.legend(loc='lower right')
    st.pyplot(fig2)
    plt.close(fig2)

st.markdown("---")

# Prediction Section
st.subheader("🔮 Make a Prediction")

col5, col6 = st.columns([2, 1])

with col5:
    st.write("Enter feature values:")
    input_cols = st.columns(4)
    with input_cols[0]:
        sepal_length = st.number_input("Sepal Length", min_value=0.0, max_value=10.0, value=5.0, step=0.1)
    with input_cols[1]:
        sepal_width = st.number_input("Sepal Width", min_value=0.0, max_value=10.0, value=3.5, step=0.1)
    with input_cols[2]:
        petal_length = st.number_input("Petal Length", min_value=0.0, max_value=10.0, value=1.5, step=0.1)
    with input_cols[3]:
        petal_width = st.number_input("Petal Width", min_value=0.0, max_value=10.0, value=0.2, step=0.1)
    
    if st.button("Predict", use_container_width=True):
        features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
        model = trained_models[selected_model]
        pred = model.predict(features)[0]
        proba = model.predict_proba(features)[0]
        
        st.success(f"**Prediction:** {class_names[pred]}")
        st.info(f"**Confidence:** {max(proba):.4f}")

with col6:
    st.write("**All Models Performance**")
    performance_data = []
    for name, m in metrics.items():
        performance_data.append({
            'Model': name,
            'Accuracy': f"{m['accuracy']:.4f}",
            'F1': f"{m['f1']:.4f}"
        })
    st.dataframe(pd.DataFrame(performance_data), use_container_width=True)
