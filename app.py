import os
import numpy as np
import trimesh
import keras
from keras import ops, layers
import gradio as gr

# --- 1. REDEFINE CUSTOM LAYERS (Necessary to load the model) ---
@keras.saving.register_keras_serializable()
def conv_bn(x, filters):
    x = layers.Conv1D(filters, kernel_size=1, padding="valid")(x)
    x = layers.BatchNormalization(momentum=0.0)(x)
    return layers.Activation("relu")(x)

@keras.saving.register_keras_serializable()
def dense_bn(x, filters):
    x = layers.Dense(filters)(x)
    x = layers.BatchNormalization(momentum=0.0)(x)
    return layers.Activation("relu")(x)

@keras.saving.register_keras_serializable()
class OrthogonalRegularizer(keras.regularizers.Regularizer):
    def __init__(self, num_features, l2reg=0.001):
        self.num_features = num_features
        self.l2reg = l2reg
        self.eye = ops.eye(num_features)

    def __call__(self, x):
        x = ops.reshape(x, (-1, self.num_features, self.num_features))
        xxt = ops.tensordot(x, x, axes=(2, 2))
        xxt = ops.reshape(xxt, (-1, self.num_features, self.num_features))
        return ops.sum(self.l2reg * ops.square(xxt - self.eye))
    
    def get_config(self):
        return {"num_features": self.num_features, "l2reg": self.l2reg}

# --- 2. LOAD THE TRAINED MODEL ---
# We don't need the tnet function here, just the class definitions above
model = keras.models.load_model("pointnet_model.keras")

# Define the Class Map (Must match your training data)
CLASS_MAP = {
    0: 'bathtub', 1: 'bed', 2: 'chair', 3: 'desk', 4: 'dresser',
    5: 'monitor', 6: 'night_stand', 7: 'sofa', 8: 'table', 9: 'toilet'
}

# --- 3. DEFINE PREDICTION FUNCTION ---
def classify_3d_object(file_obj):
    try:
        # Load the mesh file (supports .off, .obj, .stl, etc.)
        mesh = trimesh.load(file_obj.name)
        
        # Sample 2048 points (just like in training)
        points = mesh.sample(2048)
        
        # Add batch dimension: (2048, 3) -> (1, 2048, 3)
        points_batch = points[np.newaxis, ...]
        
        # Predict
        preds = model.predict(points_batch)
        score = ops.softmax(preds)
        
        # Format results for Gradio
        results = {}
        for i in range(10):
            results[CLASS_MAP[i]] = float(score[0][i])
        
        return results
    
    except Exception as e:
        return {f"Error: {str(e)}": 0.0}

# --- 4. CREATE INTERFACE ---
# This creates a web page where users upload a 3D file
iface = gr.Interface(
    fn=classify_3d_object,
    inputs=gr.Model3D(label="Upload a 3D Object (.off, .obj, .stl)"),
    outputs=gr.Label(num_top_classes=3),
    title="3D Point Cloud Classifier (PointNet)",
    description="Upload a 3D model to classify it into one of 10 categories (Chair, Table, Bathtub, etc.)"
)

iface.launch()
