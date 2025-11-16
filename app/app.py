# app.py
import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import tensorflow as tf
import cv2

# ----- CONFIG -----
MODEL_PATH = "./model/resnet50.h5"
IMG_SIZE = (224, 224)
THRESHOLD = 0.2

# ----- LOAD MODEL -----
@st.cache_resource
def load_resnet_model(path):
    model = load_model(path)
    return model

model = load_resnet_model(MODEL_PATH)

# ----- GRAD-CAM FUNCTIONS -----
def make_gradcam_heatmap(img_array, model, last_conv_layer_name="conv5_block3_out", pred_index=None):
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        loss = predictions[:, pred_index]
    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0].numpy()
    pooled_grads = pooled_grads.numpy()
    for i in range(pooled_grads.shape[-1]):
        conv_outputs[..., i] *= pooled_grads[i]
    heatmap = np.mean(conv_outputs, axis=-1)
    heatmap = np.maximum(heatmap, 0)
    heatmap /= np.max(heatmap) if np.max(heatmap) != 0 else 1
    return heatmap

def superimpose_gradcam(img, heatmap):
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    superimposed_img = cv2.addWeighted(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), 0.6, heatmap, 0.4, 0)
    return superimposed_img

# ----- STREAMLIT UI -----
st.set_page_config(page_title="Crack Detection - Inspection 4.0", layout="centered")

st.markdown("""
# Crack Detection with AI
This project analyzes images of concrete or structures to automatically detect cracks. 
The model highlights the areas most likely to contain cracks using Grad-CAM visualization.
""")

# Upload section
with st.expander("Upload Image", expanded=True):
    uploaded_file = st.file_uploader("Select a JPG or PNG image", type=["jpg", "png"])
    
if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB").resize(IMG_SIZE)
    img_array = np.array(img) / 255.0
    img_array_exp = np.expand_dims(img_array, axis=0)

    # Prediction
    prob = model.predict(img_array_exp)[0, 0]
    pred_label = "Positive" if prob > THRESHOLD else "Negative"

    # Grad-CAM
    heatmap = make_gradcam_heatmap(img_array_exp, model)
    img_cv = np.array(img)
    superimposed_img = superimpose_gradcam(img_cv, heatmap)

    # Display images side by side
    st.markdown("### Results")
    col1, col2 = st.columns(2)
    col1.image(img, caption="Original Image", use_container_width=True)
    col2.image(superimposed_img, caption="Grad-CAM", use_container_width=True)

    # Probability and prediction below
    st.markdown("---")
    st.metric(label="Crack Probability", value=f"{prob:.3f}")
    st.success(f"Prediction: {pred_label}")

# Footer
st.markdown("---")
st.markdown("© 2025 - Crack Detection Project | Nasser Chaouchi")
