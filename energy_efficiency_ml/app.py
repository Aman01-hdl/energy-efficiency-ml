import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go

# Load the saved model
model = joblib.load('model.pkl')

# Page setup
st.set_page_config(page_title="Energy Efficiency Predictor", page_icon="⚡", layout="wide")
st.title("⚡ Building Energy Efficiency Predictor")
st.markdown("Predict the **Heating Load** of a building based on its design parameters.")
st.divider()

# Input sliders on the left
st.sidebar.header("🏗️ Building Design Parameters")
X1 = st.sidebar.slider("Relative Compactness (X1)", 0.62, 0.98, 0.80)
X2 = st.sidebar.slider("Surface Area (X2) m²",      514.5, 808.5, 660.0)
X3 = st.sidebar.slider("Wall Area (X3) m²",         245.0, 416.5, 318.5)
X4 = st.sidebar.slider("Roof Area (X4) m²",         110.25, 220.5, 147.0)
X5 = st.sidebar.slider("Overall Height (X5) m",     3.5, 7.0, 5.25)
X6 = st.sidebar.slider("Orientation (X6)",          2, 5, 3)
X7 = st.sidebar.slider("Glazing Area (X7)",         0.0, 0.4, 0.1)
X8 = st.sidebar.slider("Glazing Distribution (X8)", 0, 5, 2)

# Make prediction
input_data = np.array([[X1, X2, X3, X4, X5, X6, X7, X8]])
prediction = model.predict(input_data)[0]

# Show result
col1, col2 = st.columns(2)

with col1:
    st.subheader("🎯 Predicted Heating Load")
    st.metric(label="Heating Load", value=f"{prediction:.2f} kWh/m²")

    if prediction < 15:
        st.success("✅ Low energy consumption — efficient building design")
    elif prediction < 30:
        st.warning("⚠️ Moderate energy consumption")
    else:
        st.error("🔴 High energy consumption — consider design improvements")

with col2:
    st.subheader("📊 Input Parameters")
    params = {
        'Compactness': X1, 'Surface Area': X2, 'Wall Area': X3,
        'Roof Area': X4, 'Height': X5, 'Orientation': X6,
        'Glazing Area': X7, 'Glazing Dist.': X8
    }
    fig = go.Figure(go.Bar(
        x=list(params.keys()),
        y=list(params.values()),
        marker_color='#1F4E79'
    ))
    fig.update_layout(height=300, margin=dict(t=20, b=20))
    st.plotly_chart(fig, use_container_width=True)

st.divider()
st.caption("Model: Random Forest Regressor | Dataset: UCI Energy Efficiency | R² Score: 0.9977")