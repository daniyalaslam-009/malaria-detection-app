import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import base64

# --------------------------------------------
# 🎨 BACKGROUND SETUP
# --------------------------------------------
def add_bg_from_local(image_file):
    with open(image_file, "rb") as f:
        data = f.read()
    encoded = base64.b64encode(data).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background: linear-gradient(
                rgba(0, 0, 0, 0.55),
                rgba(0, 0, 0, 0.55)
            ),
            url("data:image/jpg;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
            color: white;
            font-family: 'Segoe UI', sans-serif;
        }}

        .title {{
            font-size: 38px;
            font-weight: 700;
            text-align: center;
            color: #ff4b4b;
            text-shadow: 2px 2px 4px #000000;
        }}

        .subtitle {{
            text-align: center;
            font-size: 18px;
            color: #f5f5f5;
            margin-bottom: 30px;
        }}

        .card {{
            background-color: rgba(255, 255, 255, 0.15);
            padding: 25px;
            border-radius: 15px;
            box-shadow: 0 4px 20px rgba(0,0,0,0.3);
            backdrop-filter: blur(10px);
        }}

        .prediction {{
            font-size: 28px;
            font-weight: 600;
            text-align: center;
            margin-top: 15px;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

add_bg_from_local("background.jpg")

# --------------------------------------------
# 🧠 MODEL LOAD
# --------------------------------------------
model = tf.keras.models.load_model("malaria_model.h5")

# --------------------------------------------
# 🧬 APP CONTENT
# --------------------------------------------
st.markdown("<div class='title'>🧫 Malaria Cell Detection</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Upload a cell image to detect whether it’s Parasitized or Uninfected</div>", unsafe_allow_html=True)

uploaded_file = st.file_uploader("📤 Upload a Cell Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    with st.container():
        col1, col2 = st.columns([1, 1])

        with col1:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Cell Image", use_container_width=True)

        with col2:
            # Preprocess image
            img = image.resize((64, 64))
            img = np.array(img) / 255.0
            img = np.expand_dims(img, axis=0)

            prediction = model.predict(img)
            result = "🦠 Parasitized" if prediction[0][0] > 0.5 else "✅ Uninfected"

            # Styled prediction card
            st.markdown(
                f"""
                <div class='card'>
                    <div class='prediction'>{result}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

else:
    st.markdown("<div style='text-align:center; font-size:18px;'>👆 Please upload an image to start detection.</div>", unsafe_allow_html=True)
