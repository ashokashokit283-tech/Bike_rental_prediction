# 🚲 Bike Rental Price Prediction

An end-to-end machine learning project that predicts bike rental prices based on vehicle type, trip details, demand conditions, and customer attributes — inspired by real-world dynamic pricing systems like Uber's surge pricing.

## 📌 Overview

Rental prices rarely follow simple, straight-line logic — they depend on demand, time of day, weather, and customer behavior, often combining in non-linear ways. This project builds a complete ML pipeline to model that complexity, compares multiple algorithms, and deploys the best-performing model as an interactive web app.

## 🎯 Problem Statement

Given details about a bike rental booking (bike type, city, duration, distance, demand level, weather, etc.), predict the expected rental price — enabling data-driven, consistent pricing instead of manual guesswork.

## 📊 Dataset

- **Size:** 7,567 rows × 18 columns
- **Type:** Synthetically generated, modeled on realistic bike rental shop operations
- **Target variable:** `Rental_Price`

| Feature | Description |
|---|---|
| `Bike_Model` | Standard, Mountain, Sports, Electric Bike, Scooter |
| `Fuel_Type` | Petrol, Electric, Manual |
| `City` | 6 Indian cities |
| `Rental_Duration_Hours` | Length of rental (1–24 hrs) |
| `Distance_km` | Distance traveled |
| `Time_of_Day` | Morning / Afternoon / Evening / Night |
| `Day_Type` | Weekday / Weekend |
| `Demand_Level` | Low / Medium / High (surge-style indicator) |
| `Bike_Age_Years` | Vehicle age |
| `Customer_Rating` | Average rating (1–5) |
| `Weather_Condition` | Sunny / Cloudy / Rainy |
| `Booking_Channel` | Mobile App / Walk-in / Website |
| `Customer_Age` | Renter's age |
| `Payment_Method` | UPI / Cash / Card |
| `Is_Returning_Customer` | Yes / No |

The dataset intentionally includes **missing values, duplicate rows, and irrelevant columns** to simulate real-world data quality issues and demonstrate proper data cleaning practices.

## 🛠️ Tech Stack

`Python` · `Pandas` · `NumPy` · `Scikit-learn` · `XGBoost` · `SHAP` · `Matplotlib` · `Seaborn` · `Streamlit` · `Google Colab`

## 🔁 Workflow

1. **Data Inspection** — shape, types, summary statistics
2. **Duplicate Removal** — dropped exact duplicate rows
3. **Irrelevant Column Removal** — dropped `Rental_ID`, `Shop_Branch_Code`
4. **Missing Value Handling** — median for numeric columns, mode for categorical columns
5. **Exploratory Data Analysis** — price distribution, demand vs price, correlation heatmap
6. **Encoding** — ordinal (`Demand_Level`), binary (`Is_Returning_Customer`), one-hot (remaining categoricals)
7. **Feature Engineering** — `Is_Peak_Hour` flag from time-of-day signals
8. **Train-Test Split** — 80/20
9. **Feature Scaling** — StandardScaler (for Linear Regression)
10. **Model Training** — Linear Regression, Random Forest, XGBoost
11. **Evaluation** — RMSE, MAE, R² comparison across all models
12. **Explainability** — feature importance + SHAP summary plots
13. **Deployment** — saved model served via a Streamlit web app

## 📈 Model Comparison

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Linear Regression | *fill in your result* | *fill in* | *fill in* |
| Random Forest | *fill in your result* | *fill in* | *fill in* |
| **XGBoost (final model)** | *fill in your result* | *fill in* | *fill in* |

XGBoost was selected as the final model, as it best captures the non-linear, multiplying effects of features like demand level and weekend timing on price.

## 🔍 Key Insights

- `Demand_Level`, `Distance_km`, and `Rental_Duration_Hours` are the strongest price drivers
- Returning customers pay slightly less on average, reflecting a loyalty discount pattern
- Weekend and peak-hour bookings show a consistent price premium

## 🚀 Running the Project

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/bike-rental-price-prediction.git
cd bike-rental-price-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the notebook
Open `notebooks/Bike_Rental_Price_Prediction.ipynb` in Jupyter or Google Colab and run cells top to bottom.

### 4. Run the Streamlit app
```bash
streamlit run app/app.py
```

## 📁 Project Structure

```
Bike-Rental-Price-Prediction/
│
├── data/
│   └── bike_rental_dataset.csv
├── notebooks/
│   └── Bike_Rental_Price_Prediction.ipynb
├── models/
│   ├── bike_rental_price_model.pkl
│   └── scaler.pkl
├── app/
│   └── app.py
├── images/
│   ├── price_distribution.png
│   ├── correlation_heatmap.png
│   ├── feature_importance.png
│   └── shap_summary.png
├── requirements.txt
└── README.md
```

## 🔮 Future Scope

- Integrate real-time demand signals (live booking counts) instead of static demand levels
- Extend to a full dynamic pricing engine, similar to ride-hailing surge pricing
- Connect to the **Nearby Shops** platform as a live pricing module for its vehicle rental feature
- Retrain periodically on live production data to adapt to seasonal demand shifts

## 👤 Author

**Ashok**
B.Tech Information Technology — Dr. Mahalingam College of Engineering and Technology (MCET)
Focus: AI/ML, Automation, Full-Stack Development

---

*This project was built as an academic exercise to demonstrate an end-to-end machine learning workflow — from raw, messy data to a deployed, explainable prediction system.*
