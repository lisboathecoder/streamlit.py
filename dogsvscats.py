import streamlit as st
import numpy as np
from keras.preprocessing import load_model
from PIL import Image

model_path = 'best_model_dogs_vs_cat.h5'
model = load_model(model_path, compile=False)

def process_image(uploaded_file):
    img = Image.open(uploaded_file)
    img = img.resize((150, 150))
    img_array = np.array(img) / 255.0   
    img_array = np.expand_dims(img_array, axis=0)
    return img, img_array
st.title("Classificador de Imagens: Cachorro ou Gato")
st.write("Faça o upload de uma imagem para classificação")

uploaded_file = st.file_uploader("Escolha uma imagem", type=["jpg", "jpeg", "png"])
    
if uploaded_file is not None:
    img, img_array = process_image(uploaded_file)
    
    st.image(img, caption="Imagem carregada", use_column_width=True)
    prediction= model.predict(img_array)
    
    if prediction[0] < 0.5:
        st.write("A imagem é de um **gato**.")
    else:
        st.write("A imagem é de um **cachorro**.")