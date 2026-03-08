import streamlit as st
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

# Streamlit app title
st.title('Petrol Price Prediction')

# Load the model and scaler
# Note: AutoKeras models might need custom_objects if they used custom layers/functions
# However, for basic StructuredDataRegressor, load_model usually works fine.
try:
    model = load_model('petrol_price_prediction_autokeras.h5', compile=False)
except Exception as e:
    st.error(f"Error loading model: {e}. Make sure 'petrol_price_prediction_autokeras.h5' is in the same directory.")
    st.stop()

# Re-initialize the scaler with the original fitted data
# Since scaler object cannot be directly saved, we have to refit it or pass original data
# For simplicity, we'll assume we have access to the original unscaled df4 or refit it.
# In a real application, you'd save/load scaler parameters.

# For demonstration, let's assume we have access to the original df4 values
# In a real deployment, you would save and load the scaler parameters or the original training data.
# For this example, I'll recreate the scaler and fit it to the last known df4 values.
# You MUST ensure 'df4_original_values' is available or refit the scaler properly.

# --- IMPORTANT: Replace this with your actual method of getting original df4 data or scaler state ---
# As a placeholder, let's use a dummy array that matches the range of your training data.
# In a real scenario, you would likely save the *fitted* scaler or the original data it was fitted on.
# For now, let's mock it using the values from df4 in your notebook state if available.

# Assuming df4 from the notebook state is available as a numpy array after scaling
# We need the original unscaled df4 to fit the scaler
# Based on your notebook, df4 was originally the 'Petrol' column from a filtered DataFrame.
# Let's create a placeholder for this based on what we see in your notebook state.
# If you have the actual `df4` variable (the pandas Series before scaling) available, use that.
# Otherwise, you need to load it from a source or include it in app.py.

# Placeholder for original df4 values (replace with actual loading in production)
# This is derived from the kernel state `df4` variable's value.
# In a real application, you would save this data or the scaler itself.

# As a temporary workaround, I'm creating a dummy `df4_for_scaler_fit`
# based on the knowledge that your original data ranged from approx 70 to 150.
# This is NOT ideal for production; you should save and load the *actual* scaler or data.

# This is a critical point: The scaler needs to be fitted on the same data it was trained on.
# If `df4` (the original unscaled series) is not directly available, we need to make it available.

# Let's assume you'd provide the original unscaled `df4` to the streamlit app
# For the purpose of this demo, we'll try to re-create it or simplify.

# A more robust way: save the fitted scaler or save the original training data
# I will use a simplified approach by assuming the min/max values if the exact df4 is not easily loadable.
# OR, even better, if df4 (the unscaled series) exists in the kernel state

# For the purpose of getting this app running, I will assume we can load the full original df1
# and re-do the preprocessing steps to get the unscaled df4. This is safer.

# Re-doing preprocessing to get the correct scaler state
@st.cache_data # Cache data loading
def load_and_preprocess_data():
    df1 = pd.read_csv("/content/train_data.csv") # Adjust path if needed
    df1.rename(columns={"Petrol (USD)": "Petrol"}, inplace=True)
    df2 = df1.dropna()
    df3 = df2[df2.Petrol < 160]
    df4_original = df3.reset_index()['Petrol']
    
    scaler = MinMaxScaler(feature_range=(0,1))
    scaler.fit(np.array(df4_original).reshape(-1,1))
    return scaler, df4_original

scaler, df4_original = load_and_preprocess_data()

# Define create_dataset function
def create_dataset(dataset, time_step=1):
    dataX, dataY = [], []
    for i in range(len(dataset) - time_step - 1):
        a = dataset[i:(i + time_step), 0]
        dataX.append(a)
        dataY.append(dataset[i + time_step, 0])
    return np.array(dataX), np.array(dataY)

# Get the last 100 data points from the scaled data for prediction
# This assumes we want to predict the *next* values after the historical data.
# We need the last `time_step` values from the *original* series, scaled.

time_step = 100 # This should match your training time_step

# Ensure df4_original is scaled correctly for input to the model
df4_scaled_full = scaler.transform(np.array(df4_original).reshape(-1,1))

# Use the last 'time_step' data points from the full dataset to predict the next value
if len(df4_scaled_full) >= time_step:
    last_100_points = df4_scaled_full[-time_step:].reshape(1, time_step, 1)
    
    # Predict the next value
    predicted_scaled = model.predict(last_100_points)
    predicted_original = scaler.inverse_transform(predicted_scaled)

    st.subheader('Prediction for the Next Data Point')
    st.write(f"The predicted petrol price for the next period is: **${predicted_original[0][0]:.2f}**")

    # Visualize historical data and the predicted point
    st.subheader('Historical Data and Prediction')

    # Prepare data for plotting
    # Plot actual historical data
    plot_data_original = scaler.inverse_transform(df4_scaled_full).flatten()
    
    # Create a series with the actual data and extend with the prediction
    # Create an array to hold the full series including prediction for plotting
    plot_series = np.concatenate((plot_data_original, predicted_original.flatten()))

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(plot_data_original, label='Historical Petrol Prices', color='blue')
    ax.plot(len(plot_data_original) - 1, plot_data_original[-1], 'go', markersize=8, label='Last Known Price')
    ax.plot(len(plot_data_original), predicted_original[0][0], 'ro', markersize=8, label='Predicted Next Price')
    ax.axvline(x=len(plot_data_original) - 0.5, color='gray', linestyle='--', label='Prediction Point')

    ax.set_title('Petrol Price History and Next Prediction')
    ax.set_xlabel('Time Step')
    ax.set_ylabel('Petrol Price (USD)')
    ax.legend()
    st.pyplot(fig)

else:
    st.warning(f"Not enough data to make a prediction (need at least {time_step} points).")

st.markdown("---")
st.markdown("**Note**: This application predicts the immediate next value based on the last 100 historical data points. For multi-step forecasting or interactive inputs, the application logic would need to be expanded.")
