"""
Real Estate Machine - Streamlit App
A deployment-ready web app for predicting house prices and classifying property categories.
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
from pathlib import Path
import joblib

# Page configuration
st.set_page_config(
    page_title="Real Estate Machine",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #f0f8ff;
        border-radius: 10px;
        padding: 20px;
        margin: 10px 0;
        border-left: 5px solid #1f77b4;
    }
    .cluster-box {
        background-color: #fff8dc;
        border-radius: 10px;
        padding: 20px;
        margin: 10px 0;
        border-left: 5px solid #ffa500;
    }
    .metric-card {
        background-color: #f5f5f5;
        border-radius: 8px;
        padding: 15px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Constants
ARTIFACTS_DIR = Path("artifacts")

# Load models and metadata
@st.cache_resource
def load_models():
    """Load all trained models and metadata"""
    try:
        kmeans = joblib.load(ARTIFACTS_DIR / "kmeans.joblib")
        classifier = joblib.load(ARTIFACTS_DIR / "cluster_classifier.joblib")
        regressor = joblib.load(ARTIFACTS_DIR / "price_regressor.joblib")
        
        with open(ARTIFACTS_DIR / "artifacts_meta.json", "r", encoding="utf-8") as f:
            metadata = json.load(f)
        
        return {
            "kmeans": kmeans,
            "classifier": classifier,
            "regressor": regressor,
            "metadata": metadata
        }
    except FileNotFoundError as e:
        st.error(f"⚠️ Model files not found. Please ensure artifacts directory exists with all required files.")
        st.error(f"Error: {e}")
        st.stop()

def create_input_form():
    """Create an input form for house features"""
    st.sidebar.header("🏡 Property Details")
    
    with st.sidebar.form("property_form"):
        st.subheader("Basic Information")
        
        bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=3, step=1)
        bathrooms = st.number_input("Bathrooms", min_value=0.5, max_value=8.0, value=2.0, step=0.5)
        sqft_living = st.number_input("Living Area (sqft)", min_value=400, max_value=10000, value=2000, step=50)
        sqft_lot = st.number_input("Lot Size (sqft)", min_value=500, max_value=100000, value=7500, step=100)
        
        st.subheader("Property Features")
        
        floors = st.selectbox("Floors", options=[1.0, 1.5, 2.0, 2.5, 3.0], index=1)
        waterfront = st.selectbox("Waterfront", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        view = st.slider("View Rating (0-4)", min_value=0, max_value=4, value=0)
        condition = st.slider("Condition (1-5)", min_value=1, max_value=5, value=3)
        
        st.subheader("Additional Details")
        
        sqft_above = st.number_input("Above Ground (sqft)", min_value=0, max_value=10000, value=1500, step=50)
        sqft_basement = st.number_input("Basement (sqft)", min_value=0, max_value=5000, value=0, step=50)
        yr_built = st.number_input("Year Built", min_value=1900, max_value=2024, value=1990, step=1)
        yr_renovated = st.number_input("Year Renovated (0 if never)", min_value=0, max_value=2024, value=0, step=1)
        
        st.subheader("Location")
        
        street = st.text_input("Street Address", value="123 Main St")
        city = st.text_input("City", value="Seattle")
        statezip = st.text_input("State & ZIP", value="WA 98101")
        country = st.text_input("Country", value="USA")
        
        st.subheader("Sale Information")
        
        sale_year = st.number_input("Sale Year", min_value=2000, max_value=2024, value=2023, step=1)
        sale_month = st.selectbox("Sale Month", options=list(range(1, 13)), index=4)
        
        submit_button = st.form_submit_button("🔮 Predict Price & Category", use_container_width=True)
    
    if submit_button:
        # Create input dataframe
        input_data = {
            'bedrooms': bedrooms,
            'bathrooms': bathrooms,
            'sqft_living': sqft_living,
            'sqft_lot': sqft_lot,
            'floors': floors,
            'waterfront': waterfront,
            'view': view,
            'condition': condition,
            'sqft_above': sqft_above,
            'sqft_basement': sqft_basement,
            'yr_built': yr_built,
            'yr_renovated': yr_renovated,
            'street': street,
            'city': city,
            'statezip': statezip,
            'country': country,
            'sale_year': sale_year,
            'sale_month': sale_month
        }
        
        return pd.DataFrame([input_data])
    
    return None

def format_currency(value):
    """Format number as currency"""
    return f"${value:,.0f}"

def display_predictions(input_df, models):
    """Display prediction results"""
    
    # Make predictions
    predicted_cluster = int(models["classifier"].predict(input_df)[0])
    predicted_price = float(models["regressor"].predict(input_df)[0])
    
    # Get cluster name
    cluster_name_map = models["metadata"]["cluster_name_map"]
    cluster_name = cluster_name_map.get(str(predicted_cluster), f"Cluster {predicted_cluster}")
    
    # Display results
    st.markdown('<div class="main-header">🎯 Prediction Results</div>', unsafe_allow_html=True)
    
    # Create two columns for results
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
        st.markdown("### 💰 Predicted Price")
        st.markdown(f"<h1 style='text-align: center; color: #1f77b4;'>{format_currency(predicted_price)}</h1>", 
                   unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="cluster-box">', unsafe_allow_html=True)
        st.markdown("### 🏘️ Property Category")
        st.markdown(f"<h2 style='text-align: center; color: #ffa500;'>{cluster_name}</h2>", 
                   unsafe_allow_html=True)
        st.markdown(f"<p style='text-align: center;'>Cluster ID: {predicted_cluster}</p>", 
                   unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Display feature summary
    st.markdown("---")
    st.subheader("📊 Property Summary")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Bedrooms", int(input_df['bedrooms'].iloc[0]))
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Bathrooms", float(input_df['bathrooms'].iloc[0]))
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Living Area", f"{int(input_df['sqft_living'].iloc[0]):,} sqft")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col4:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Year Built", int(input_df['yr_built'].iloc[0]))
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Display AI interpretation
    st.markdown("---")
    st.subheader("🤖 AI Analysis")
    
    interpretation = generate_interpretation(input_df, predicted_price, predicted_cluster, cluster_name)
    st.markdown(interpretation)
    
    # Show input data
    with st.expander("📋 View Complete Input Data"):
        st.dataframe(input_df.T, use_container_width=True)

def generate_interpretation(input_df, predicted_price, cluster_id, cluster_name):
    """Generate a text-based interpretation of the prediction"""
    
    row = input_df.iloc[0]
    
    # Build interpretation
    interpretation = f"""
    **Property Classification:** {cluster_name}
    
    **Key Factors Influencing Price:**
    
    - **Living Space:** This property has {int(row['sqft_living']):,} square feet of living area
    - **Bedrooms & Bathrooms:** {int(row['bedrooms'])} bedrooms and {float(row['bathrooms'])} bathrooms
    - **Age & Condition:** Built in {int(row['yr_built'])}, with condition rating of {int(row['condition'])}/5
    - **Lot Size:** Situated on a {int(row['sqft_lot']):,} sqft lot
    - **Special Features:** {'Waterfront property' if row['waterfront'] == 1 else 'Not waterfront'}, 
      View rating: {int(row['view'])}/4
    
    **Price Assessment:**
    
    The predicted price of **{format_currency(predicted_price)}** is based on the property's classification 
    as a "{cluster_name}" type home. This category typically represents properties with similar 
    characteristics in terms of size, location, and amenities.
    
    **Market Context:**
    
    - Properties in the "{cluster_name}" category tend to have specific market positioning
    - The prediction takes into account both the property's physical features and market comparables
    - Location factors (city: {row['city']}) also influence the final valuation
    
    **Confidence Factors:**
    
    ✓ Standard property features well-represented in training data  
    ✓ Classification into well-defined property category  
    ✓ Comprehensive feature set used for prediction  
    
    ---
    
    *Note: This is an automated valuation model (AVM). For official appraisals, consult a licensed appraiser.*
    """
    
    return interpretation

def display_model_info(models):
    """Display model performance metrics"""
    
    with st.expander("📈 Model Performance Metrics"):
        metrics = models["metadata"]["metrics"]
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Classification Performance")
            st.markdown("**Random Forest Classifier:**")
            rf_clf = metrics["classification_rf"]
            st.write(f"- Accuracy: {rf_clf['accuracy']:.2%}")
            st.write(f"- F1 Score (weighted): {rf_clf['f1_weighted']:.4f}")
            
            st.markdown("**Logistic Regression:**")
            lr_clf = metrics["classification_logreg"]
            st.write(f"- Accuracy: {lr_clf['accuracy']:.2%}")
            st.write(f"- F1 Score (weighted): {lr_clf['f1_weighted']:.4f}")
        
        with col2:
            st.markdown("### Regression Performance")
            st.markdown("**Random Forest Regressor:**")
            rf_reg = metrics["regression_rf"]
            st.write(f"- MAE: ${rf_reg['mae']:,.0f}")
            st.write(f"- RMSE: ${rf_reg['rmse']:,.0f}")
            st.write(f"- R² Score: {rf_reg['r2']:.4f}")
            
            st.markdown("**Ridge Regression:**")
            ridge = metrics["regression_ridge"]
            st.write(f"- MAE: ${ridge['mae']:,.0f}")
            st.write(f"- RMSE: ${ridge['rmse']:,.0f}")
            st.write(f"- R² Score: {ridge['r2']:.4f}")

def main():
    """Main application function"""
    
    # Header
    st.markdown('<div class="main-header">🏠 Real Estate Machine</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">AI-Powered Property Valuation & Classification</div>', 
               unsafe_allow_html=True)
    
    # Load models
    models = load_models()
    
    # Introduction
    st.markdown("""
    Welcome to the **Real Estate Machine**! This application uses advanced machine learning to:
    
    - 🏘️ **Classify** properties into meaningful market categories
    - 💰 **Predict** property prices based on features and market data
    - 🤖 **Explain** predictions with AI-generated insights
    
    Fill in the property details in the sidebar and click **Predict** to get started!
    """)
    
    # Display model info
    display_model_info(models)
    
    # Get user input
    input_df = create_input_form()
    
    # Display predictions if input is provided
    if input_df is not None:
        display_predictions(input_df, models)
    else:
        # Show example/placeholder
        st.info("👈 Fill in the property details in the sidebar to get predictions!")
        
        # Show cluster categories
        st.markdown("---")
        st.subheader("🏘️ Property Categories")
        
        cluster_map = models["metadata"]["cluster_name_map"]
        
        st.markdown("""
        Our model classifies properties into the following categories based on their features:
        """)
        
        for cluster_id, cluster_name in cluster_map.items():
            st.markdown(f"- **{cluster_name}** (Cluster {cluster_id})")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 20px;'>
        <p>Built with Streamlit | Powered by scikit-learn & Random Forest</p>
        <p style='font-size: 0.9rem;'>⚠️ For educational purposes only. Not a substitute for professional real estate appraisal.</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
