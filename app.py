import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from PIL import Image

st.set_page_config(page_title="CNN – Image Classifier", page_icon="🖼️", layout="wide")

st.title("🖼️ CNN – Convolutional Neural Network Image Classifier")
st.markdown("A **CNN** trained on **CIFAR-10** (10 classes of 32×32 colour images).")

CLASSES = ["Airplane","Automobile","Bird","Cat","Deer","Dog","Frog","Horse","Ship","Truck"]

st.sidebar.header("⚙️ Hyper-parameters")
epochs     = st.sidebar.slider("Epochs",        1, 20, 5)
batch_size = st.sidebar.slider("Batch Size",    16, 128, 64, step=16)
filters1   = st.sidebar.slider("Conv Layer 1 Filters", 16, 64, 32, step=16)
filters2   = st.sidebar.slider("Conv Layer 2 Filters", 32, 128, 64, step=16)

@st.cache_data
def load_cifar():
    (X_train, y_train), (X_test, y_test) = keras.datasets.cifar10.load_data()
    X_train = X_train.astype("float32") / 255.0
    X_test  = X_test.astype("float32")  / 255.0
    return X_train, y_train, X_test, y_test

st.subheader("📦 Dataset: CIFAR-10")
if st.button("Load CIFAR-10 Dataset"):
    with st.spinner("Downloading CIFAR-10 …"):
        X_train, y_train, X_test, y_test = load_cifar()
    st.success(f"Loaded {X_train.shape[0]} training + {X_test.shape[0]} test images")
    st.session_state["cnn_data"] = (X_train, y_train, X_test, y_test)

    fig, axes = plt.subplots(2, 8, figsize=(14, 4))
    for i, ax in enumerate(axes.flat):
        ax.imshow(X_train[i])
        ax.set_title(CLASSES[y_train[i][0]], fontsize=7)
        ax.axis("off")
    st.pyplot(fig)

if st.button("🚀 Train CNN Model"):
    if "cnn_data" not in st.session_state:
        st.warning("Load dataset first.")
    else:
        X_train, y_train, X_test, y_test = st.session_state["cnn_data"]
        with st.spinner("Training CNN … (this may take a few minutes)"):
            model = keras.Sequential([
                layers.Conv2D(filters1, (3,3), activation="relu", padding="same", input_shape=(32,32,3)),
                layers.MaxPooling2D((2,2)),
                layers.Conv2D(filters2, (3,3), activation="relu", padding="same"),
                layers.MaxPooling2D((2,2)),
                layers.Flatten(),
                layers.Dense(128, activation="relu"),
                layers.Dropout(0.3),
                layers.Dense(10,  activation="softmax"),
            ])
            model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
            history = model.fit(X_train, y_train, epochs=epochs,
                                batch_size=batch_size, validation_split=0.1, verbose=0)

        loss, acc = model.evaluate(X_test, y_test, verbose=0)
        st.success(f"✅ Test Accuracy: **{acc*100:.2f}%** | Loss: **{loss:.4f}**")

        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots()
            ax.plot(history.history["accuracy"],     label="Train")
            ax.plot(history.history["val_accuracy"], label="Val")
            ax.set_title("Accuracy"); ax.legend()
            st.pyplot(fig)
        with col2:
            fig2, ax2 = plt.subplots()
            ax2.plot(history.history["loss"],     label="Train")
            ax2.plot(history.history["val_loss"], label="Val")
            ax2.set_title("Loss"); ax2.legend()
            st.pyplot(fig2)

        st.session_state["cnn_model"] = model

st.subheader("🔮 Predict Your Own Image")
uploaded_img = st.file_uploader("Upload any 32×32 image (or any image – it will be resized)", type=["png","jpg","jpeg"])
if uploaded_img:
    img = Image.open(uploaded_img).resize((32, 32))
    st.image(img, caption="Input image (32×32)", width=128)
    if "cnn_model" not in st.session_state:
        st.warning("Train the model first.")
    else:
        arr  = np.array(img).astype("float32") / 255.0
        arr  = arr[..., :3]                     # drop alpha if present
        arr  = np.expand_dims(arr, 0)
        pred = st.session_state["cnn_model"].predict(arr, verbose=0)[0]
        top3 = np.argsort(pred)[::-1][:3]
        st.write("**Top-3 Predictions:**")
        for idx in top3:
            st.write(f"  {CLASSES[idx]}: {pred[idx]*100:.1f}%")

st.markdown("---")
st.markdown("**Architecture:** Conv2D → MaxPool → Conv2D → MaxPool → Flatten → Dense → Dropout → Softmax(10)")
