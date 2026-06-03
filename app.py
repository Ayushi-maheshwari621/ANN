import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import pickle

# Load model and preprocessors
model = tf.keras.models.load_model('churn_model.h5')

with open('onehot_encoder.pkl', 'rb') as f:
    onehot_encoder = pickle.load(f)

with open('label_encoder.pkl', 'rb') as f:
    label_encoder = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Streamlit App
st.title('Customer Churn Prediction')

# User Inputs
geography = st.selectbox('Geography', onehot_encoder.categories_[0])
gender = st.selectbox('Gender', label_encoder.classes_)
age = st.slider('Age', 18, 100)
balance = st.number_input('Balance', min_value=0.0)
creditscore = st.number_input('Credit Score', min_value=300, max_value=900)
tenure = st.slider('Tenure', 0, 10)
numofproducts = st.slider('Number of Products', 1, 4)
hascrcard = st.selectbox('Has Credit Card', [1, 0])
isactivemember = st.selectbox('Is Active Member', [1, 0])
estimatedsalary = st.number_input('Estimated Salary', min_value=0.0)

# Prepare input data
input_data = pd.DataFrame({
    'CreditScore': [creditscore],
    'Gender': [label_encoder.transform([gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [numofproducts],
    'HasCrCard': [hascrcard],
    'IsActiveMember': [isactivemember],
    'EstimatedSalary': [estimatedsalary]
})

# One-hot encode Geography
geography_encoded = onehot_encoder.transform([[geography]]).toarray()

geo_encoded_df = pd.DataFrame(
    geography_encoded,
    columns=onehot_encoder.get_feature_names_out(['Geography'])
)

# Combine data
input_df = pd.concat(
    [input_data.reset_index(drop=True),
     geo_encoded_df.reset_index(drop=True)],
    axis=1
)

# Match column order used during scaler training
if hasattr(scaler, "feature_names_in_"):
    input_df = input_df.reindex(
        columns=scaler.feature_names_in_,
        fill_value=0
    )

# Scale features
input_df_scaled = scaler.transform(input_df)

# Predict
prediction = model.predict(input_df_scaled)
prediction_probability = prediction[0][0]

st.subheader("Prediction Result")
st.write(f"Churn Probability: {prediction_probability:.2%}")

if prediction_probability > 0.5:
    st.error("The customer is likely to churn.")
else:
    st.success("The customer is not likely to churn.")