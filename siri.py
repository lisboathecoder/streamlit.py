import pickle
import numpy as np
import streamlit as st
from sklearn.datasets import load_iris
from PIL import Image

st.title("Previsão de Espécie - Base Iris")

with open('qda_model.pkl', 'rb') as file:
    loaded_model = pickle.load(file)

iris = load_iris()
feature_names = iris.feature_names
target_names = iris.target_names

st.write("### Insira os valores das caractéristicas")
input_data = []
for feature in feature_names:
    value = st.number_input(f"Insira o valor para {feature}", min_value = 0.0, max_value = 30.0, step = 0.1)
    input_data.append(value)

if st.button("Realizar Previsão"):
    input_data = np.array(input_data).reshape(1, -1)
    prediction = loaded_model.predict(input_data)[0]
    prediction_label = target_names[prediction]

    st.write(f"### Resultado da Previsão: **{prediction_label.capitalize()}**")
    image_path = "C:/Users/AlunoDS/Documents/pyds/img/"+str(prediction_label)+".jpg"
    
    print(image_path)
    image = Image.open(image_path)
    try:
        st.image(image, caption=f"Espécie: {prediction_label.capitalize()}", use_column_width=True)
    except FileNotFoundError:
        st.write("Imagem não encontrada para a espécie prevista.")
    