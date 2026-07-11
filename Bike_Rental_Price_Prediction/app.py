"""
Bike Rental Price Prediction App
=================================
A production-ready Streamlit application that predicts bike rental prices
using a pre-trained XGBoost regression model.

Run with: streamlit run app.py

Required files in the same directory:
    - bike_rental_price_model.pkl  (trained XGBoost model, joblib format)
    - scaler.pkl                   (StandardScaler, joblib format - loaded but
                                     not applied to features since XGBoost was
                                     trained on unscaled numeric inputs)
"""

import streamlit as st
import pandas as pd
import joblib
import os

# --------------------------------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Bike Rental Price Predictor",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# CONSTANTS: dropdown options, matching the dataset exactly
# --------------------------------------------------------------------------
BIKE_MODELS = ["Standard Bike", "Mountain Bike", "Sports Bike", "Electric Bike", "Scooter"]
FUEL_TYPES = ["Petrol", "Electric", "Manual"]
CITIES = ["Mumbai", "Bangalore", "Delhi", "Chennai", "Hyderabad", "Pune"]
TIME_OF_DAY = ["Morning", "Afternoon", "Evening", "Night"]
DAY_TYPES = ["Weekday", "Weekend"]
DEMAND_LEVELS = ["Low", "Medium", "High"]
WEATHER_CONDITIONS = ["Sunny", "Cloudy", "Rainy"]
BOOKING_CHANNELS = ["Mobile App", "Walk-in", "Website"]
PAYMENT_METHODS = ["UPI", "Cash", "Card"]

# Ordinal / binary encoding maps used during training
DEMAND_LEVEL_MAP = {"Low": 0, "Medium": 1, "High": 2}
RETURNING_CUSTOMER_MAP = {"Yes": 1, "No": 0}

# --------------------------------------------------------------------------
# FINAL MODEL COLUMN ORDER
# --------------------------------------------------------------------------
# This mirrors pd.get_dummies(df, drop_first=True) applied to the categorical
# columns (pandas one-hot-encodes in alphabetical order of category values,
# and drop_first drops the first alphabetical category). If your actual
# X_train.columns order differs, update MODEL_COLUMNS below to match exactly -
# the model will silently mispredict if the column order/names don't line up.
MODEL_COLUMNS = [
    # Numeric / ordinal / binary (unscaled, used directly by XGBoost)
    "Rental_Duration_Hours",
    "Distance_km",
    "Demand_Level",
    "Bike_Age_Years",
    "Customer_Rating",
    "Customer_Age",
    "Is_Returning_Customer",
    # Bike_Model (drop_first removes "Electric Bike")
    "Bike_Model_Mountain Bike",
    "Bike_Model_Scooter",
    "Bike_Model_Sports Bike",
    "Bike_Model_Standard Bike",
    # Fuel_Type (drop_first removes "Electric")
    "Fuel_Type_Manual",
    "Fuel_Type_Petrol",
    # City (drop_first removes "Bangalore")
    "City_Chennai",
    "City_Delhi",
    "City_Hyderabad",
    "City_Mumbai",
    "City_Pune",
    # Time_of_Day (drop_first removes "Afternoon")
    "Time_of_Day_Evening",
    "Time_of_Day_Morning",
    "Time_of_Day_Night",
    # Day_Type (drop_first removes "Weekday")
    "Day_Type_Weekend",
    # Weather_Condition (drop_first removes "Cloudy")
    "Weather_Condition_Rainy",
    "Weather_Condition_Sunny",
    # Booking_Channel (drop_first removes "Mobile App")
    "Booking_Channel_Walk-in",
    "Booking_Channel_Website",
    # Payment_Method (drop_first removes "Card")
    "Payment_Method_Cash",
    "Payment_Method_UPI",
    # Derived feature engineered during training (Cell 26 in notebook)
    "Is_Peak_Hour",
]

MODEL_PATH = "bike_rental_price_model.pkl"
SCALER_PATH = "scaler.pkl"

# --------------------------------------------------------------------------
# CUSTOM CSS - minimal, flat, polished look
# --------------------------------------------------------------------------
def inject_custom_css():
    st.markdown(
        """
        <style>
            /* Overall page */
            .main {
                background-color: #FAFAFA;
            }
            .block-container {
                padding-top: 2rem;
                padding-bottom: 2rem;
            }

            /* Header banner */
            .app-header {
                background: linear-gradient(90deg, #1F6FEB 0%, #3B8BFF 100%);
                padding: 28px 32px;
                border-radius: 12px;
                margin-bottom: 28px;
            }
            .app-header h1 {
                color: #FFFFFF;
                font-size: 2rem;
                font-weight: 700;
                margin: 0;
            }
            .app-header p {
                color: #EAF2FF;
                font-size: 0.95rem;
                margin-top: 6px;
                margin-bottom: 0;
            }

            /* Section subheaders */
            .section-title {
                font-size: 1.05rem;
                font-weight: 600;
                color: #1F2937;
                margin-top: 6px;
                margin-bottom: 10px;
                border-left: 4px solid #1F6FEB;
                padding-left: 10px;
            }

            /* Predict button */
            div.stButton > button {
                width: 100%;
                background-color: #1F6FEB;
                color: white;
                font-weight: 600;
                font-size: 1rem;
                padding: 0.65rem 0;
                border-radius: 8px;
                border: none;
                transition: background-color 0.2s ease-in-out, transform 0.1s ease-in-out;
            }
            div.stButton > button:hover {
                background-color: #1657C4;
                transform: translateY(-1px);
            }

            /* Result card */
            .result-card {
                background-color: #EAF2FF;
                border: 1px solid #C9DDFF;
                border-radius: 14px;
                padding: 28px 20px;
                text-align: center;
                box-shadow: 0 2px 10px rgba(31, 111, 235, 0.12);
                margin-bottom: 18px;
            }
            .result-card .price-label {
                font-size: 0.95rem;
                color: #475569;
                margin-bottom: 6px;
            }
            .result-card .price-value {
                font-size: 2.4rem;
                font-weight: 800;
                color: #1F6FEB;
            }

            /* Summary card */
            .summary-card {
                background-color: #FFFFFF;
                border: 1px solid #E5E7EB;
                border-radius: 12px;
                padding: 18px 20px;
                margin-bottom: 16px;
            }

            /* Disclaimer */
            .disclaimer {
                font-size: 0.8rem;
                color: #6B7280;
                margin-top: 10px;
                font-style: italic;
            }

            /* Footer */
            .footer {
                text-align: center;
                color: #9CA3AF;
                font-size: 0.8rem;
                margin-top: 30px;
            }

            hr {
                margin: 18px 0;
                border: none;
                border-top: 1px solid #E5E7EB;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------
# MODEL LOADING
# --------------------------------------------------------------------------
@st.cache_resource
def load_model():
    """Load the trained XGBoost model from disk."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"'{MODEL_PATH}' not found. Please place the trained model file "
            "in the same directory as this app."
        )
    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_scaler():
    """Load the StandardScaler from disk (kept for reference / future use;
    not applied to XGBoost inputs since XGBoost was trained on raw values)."""
    if not os.path.exists(SCALER_PATH):
        return None
    return joblib.load(SCALER_PATH)


# --------------------------------------------------------------------------
# INPUT DATAFRAME BUILDER
# --------------------------------------------------------------------------
def build_input_dataframe(inputs: dict) -> pd.DataFrame:
    """
    Build a single-row DataFrame matching the exact column structure the
    XGBoost model was trained on: ordinal/binary columns kept as-is, numeric
    columns kept unscaled, and categorical columns one-hot encoded manually
    (equivalent to pd.get_dummies(..., drop_first=True) at training time).
    """
    # Start every one-hot column at 0, then flip the relevant ones to 1
    row = {col: 0 for col in MODEL_COLUMNS}

    # Numeric / ordinal / binary values (used directly, unscaled)
    row["Rental_Duration_Hours"] = inputs["Rental_Duration_Hours"]
    row["Distance_km"] = inputs["Distance_km"]
    row["Demand_Level"] = DEMAND_LEVEL_MAP[inputs["Demand_Level"]]
    row["Bike_Age_Years"] = inputs["Bike_Age_Years"]
    row["Customer_Rating"] = inputs["Customer_Rating"]
    row["Customer_Age"] = inputs["Customer_Age"]
    row["Is_Returning_Customer"] = RETURNING_CUSTOMER_MAP[inputs["Is_Returning_Customer"]]

    # One-hot encoded categorical columns (only set the flag if the
    # corresponding dummy column exists, i.e. it wasn't the dropped baseline)
    onehot_col = f"Bike_Model_{inputs['Bike_Model']}"
    if onehot_col in row:
        row[onehot_col] = 1

    onehot_col = f"Fuel_Type_{inputs['Fuel_Type']}"
    if onehot_col in row:
        row[onehot_col] = 1

    onehot_col = f"City_{inputs['City']}"
    if onehot_col in row:
        row[onehot_col] = 1

    onehot_col = f"Time_of_Day_{inputs['Time_of_Day']}"
    if onehot_col in row:
        row[onehot_col] = 1

    onehot_col = f"Day_Type_{inputs['Day_Type']}"
    if onehot_col in row:
        row[onehot_col] = 1

    onehot_col = f"Weather_Condition_{inputs['Weather_Condition']}"
    if onehot_col in row:
        row[onehot_col] = 1

    onehot_col = f"Booking_Channel_{inputs['Booking_Channel']}"
    if onehot_col in row:
        row[onehot_col] = 1

    onehot_col = f"Payment_Method_{inputs['Payment_Method']}"
    if onehot_col in row:
        row[onehot_col] = 1

    # Derived feature: Is_Peak_Hour = 1 if Time_of_Day is Morning or Evening
    # (matches training notebook Cell 26: sum of Time_of_Day_Morning + Time_of_Day_Evening)
    row["Is_Peak_Hour"] = 1 if inputs["Time_of_Day"] in ("Morning", "Evening") else 0

    # Ensure column order matches the training-time X_train.columns exactly
    df = pd.DataFrame([row])[MODEL_COLUMNS]
    return df


# --------------------------------------------------------------------------
# PREDICTION
# --------------------------------------------------------------------------
def predict_price(model, input_df: pd.DataFrame) -> float:
    """Run the XGBoost model on the prepared input row and return the price."""
    prediction = model.predict(input_df)
    return float(prediction[0])


# --------------------------------------------------------------------------
# SIDEBAR
# --------------------------------------------------------------------------
def render_sidebar():
    with st.sidebar:
        st.markdown("### About this App")
        st.write(
            "This tool estimates bike rental prices using a machine learning "
            "model trained on historical rental data."
        )
        st.markdown("---")
        st.markdown(
            "**Built by** Nearby Shops Platform Team \n"
            "**Model:** XGBoost Regression \n"
            "**Project:** Bike Rental Price Prediction"
        )
        st.markdown("---")
        st.caption(
            "Adjust the inputs on the main page and click **Predict Price** "
            "to get an instant estimate."
        )


# --------------------------------------------------------------------------
# HEADER
# --------------------------------------------------------------------------
def render_header():
    st.markdown(
        """
        <div class="app-header">
            <h1>🚲 Bike Rental Price Predictor</h1>
            <p>Get an instant, data-driven estimate of your bike rental price based on trip and customer details.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------
# INPUT FORM (left column)
# --------------------------------------------------------------------------
def render_input_form():
    inputs = {}

    st.markdown('<div class="section-title">Vehicle Details</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        inputs["Bike_Model"] = st.selectbox("Bike Model", BIKE_MODELS)
        inputs["Bike_Age_Years"] = st.slider("Bike Age (Years)", 0, 8, 2)
    with c2:
        inputs["Fuel_Type"] = st.selectbox("Fuel Type", FUEL_TYPES)
        inputs["Weather_Condition"] = st.selectbox("Weather Condition", WEATHER_CONDITIONS)

    st.markdown("---")
    st.markdown('<div class="section-title">Trip Details</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        inputs["City"] = st.selectbox("City", CITIES)
        inputs["Rental_Duration_Hours"] = st.slider("Rental Duration (Hours)", 1, 24, 4)
        inputs["Time_of_Day"] = st.selectbox("Time of Day", TIME_OF_DAY)
    with c2:
        inputs["Distance_km"] = st.number_input(
            "Distance (km)", min_value=0.0, max_value=100.0, value=10.0, step=0.5
        )
        inputs["Day_Type"] = st.radio("Day Type", DAY_TYPES, horizontal=True)
        inputs["Demand_Level"] = st.select_slider("Demand Level", options=DEMAND_LEVELS, value="Medium")

    st.markdown("---")
    st.markdown('<div class="section-title">Customer Details</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        inputs["Customer_Age"] = st.slider("Customer Age", 18, 55, 28)
        inputs["Customer_Rating"] = st.slider("Customer Rating", 2.5, 5.0, 4.0, step=0.1)
    with c2:
        inputs["Is_Returning_Customer"] = "Yes" if st.toggle("Returning Customer", value=False) else "No"

    st.markdown("---")
    st.markdown('<div class="section-title">Booking Details</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        inputs["Booking_Channel"] = st.selectbox("Booking Channel", BOOKING_CHANNELS)
    with c2:
        inputs["Payment_Method"] = st.selectbox("Payment Method", PAYMENT_METHODS)

    st.markdown("---")
    predict_clicked = st.button("Predict Price")

    return inputs, predict_clicked


# --------------------------------------------------------------------------
# RESULT DISPLAY (right column)
# --------------------------------------------------------------------------
def render_result(price: float, inputs: dict):
    st.markdown(
        f"""
        <div class="result-card">
            <div class="price-label">Estimated Rental Price</div>
            <div class="price-value">Rs. {price:,.2f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="summary-card">', unsafe_allow_html=True)
    st.markdown("**Booking Summary**")
    summary_df = pd.DataFrame(
        {
            "Field": [
                "Bike Model", "Fuel Type", "City", "Rental Duration (Hrs)",
                "Distance (km)", "Time of Day", "Day Type", "Demand Level",
                "Bike Age (Yrs)", "Customer Rating", "Weather", "Booking Channel",
                "Customer Age", "Payment Method", "Returning Customer",
            ],
            "Value": [
                inputs["Bike_Model"], inputs["Fuel_Type"], inputs["City"],
                inputs["Rental_Duration_Hours"], inputs["Distance_km"],
                inputs["Time_of_Day"], inputs["Day_Type"], inputs["Demand_Level"],
                inputs["Bike_Age_Years"], inputs["Customer_Rating"],
                inputs["Weather_Condition"], inputs["Booking_Channel"],
                inputs["Customer_Age"], inputs["Payment_Method"],
                inputs["Is_Returning_Customer"],
            ],
        }
    )
    st.dataframe(summary_df, hide_index=True, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        '<div class="disclaimer">This is an estimated price based on a machine '
        "learning model and may vary from actual pricing.</div>",
        unsafe_allow_html=True,
    )


def render_placeholder():
    st.markdown(
        """
        <div class="result-card">
            <div class="price-label">Estimated Rental Price</div>
            <div class="price-value">Rs. --.--</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="summary-card">Fill in the details on the left and click '
        "<b>Predict Price</b> to see your estimate here.</div>",
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------
# FOOTER
# --------------------------------------------------------------------------
def render_footer():
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(
        '<div class="footer">© 2026 Bike Rental Price Prediction Project | '
        "Powered by XGBoost & Streamlit</div>",
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------
def main():
    inject_custom_css()
    render_sidebar()
    render_header()

    left_col, right_col = st.columns([1.3, 1])

    with left_col:
        with st.container():
            inputs, predict_clicked = render_input_form()

    with right_col:
        with st.container():
            if predict_clicked:
                try:
                    model = load_model()
                    input_df = build_input_dataframe(inputs)
                    price = predict_price(model, input_df)
                    render_result(price, inputs)
                except FileNotFoundError as e:
                    st.error(str(e))
                except Exception as e:
                    st.error(f"Something went wrong while predicting the price: {e}")
            else:
                render_placeholder()

    render_footer()


if __name__ == "__main__":
    main()