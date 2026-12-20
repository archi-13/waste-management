# Waste Volume Forecasting using RNN and LSTM

A deep learning project that forecasts **waste volume** from historical data using a **Simple RNN** and a stacked **LSTM** network built with TensorFlow/Keras.

## Overview

The notebook treats waste volume as a time series. It converts the series into sliding windows (the previous 10 time steps are used to predict the next value), trains a Simple RNN and then a deeper 3-layer LSTM, and compares the predictions against the actual values.

## Dataset

- **File:** `optimized_waste_management_data.csv`
- **Size:** 1,461 daily records (starting 01-01-2020), 8 columns, no missing values in `waste_volume`
- **Columns:** `date`, `waste_volume`, `organic_waste`, `recyclable_waste`, `hazardous_waste`, `collection_frequency`, `landfill_capacity_used`, `recycling_rate`
- **Column used for forecasting:** `waste_volume` (the other columns are not used by the notebook)
- **Source:** *add the dataset link or source here*

## Workflow

1. Load the dataset and select the `waste_volume` column
2. Scale values to the 0 to 1 range with `MinMaxScaler`
3. Create sequences with a window length of 10
4. Split into 80% training and 20% testing (1,160 train / 291 test sequences)
5. **Model 1, Simple RNN:** `SimpleRNN(50)` → `Dropout(0.2)` → `Dense(1)` (2,651 parameters)
6. **Model 2, stacked LSTM:** `LSTM(64)` → `LSTM(32)` → `LSTM(16)`, each followed by `Dropout(0.2)`, then `Dense(1)` (32,465 parameters), trained with `EarlyStopping`
7. Train with the Adam optimizer and MSE loss (up to 50 epochs, batch size 32)
8. Evaluate with MSE and MAE, inverse-transform predictions, and plot actual vs. predicted values

## Results

**Simple RNN (test set, scaled values):**

| Metric | Value |
|---|---|
| Test Loss (MSE) | 0.0089 |
| Test MAE | 0.0756 |

The notebook also plots actual vs. predicted waste volume for the test set.

## Tech Stack

- Python 3
- TensorFlow / Keras
- Scikit-learn
- Pandas, NumPy
- Matplotlib
- Jupyter Notebook

## Project Structure

```
waste-management/
├── wastemanagement.ipynb                  # Main notebook
├── optimized_waste_management_data.csv    # Dataset
├── requirements.txt                       # Dependencies
└── README.md                              # Project documentation
```

## Getting Started

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/waste-management.git
   cd waste-management
   ```

2. **(Optional) Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate      # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the notebook**
   ```bash
   jupyter notebook wastemanagement.ipynb
   ```

5. Run all cells from top to bottom.

## Future Improvements

- Split the data chronologically instead of randomly, which is the correct approach for time series and avoids leakage between train and test windows
- Use more input features (not just `waste_volume`), such as date, weather or location
- Compare with GRU, Bidirectional LSTM and classical models such as ARIMA
- Tune the window length, layers and learning rate
- Report RMSE and R-squared alongside MAE
- Replace `input_shape` in the first layer with an `Input(...)` layer to remove the Keras warning

## Author

**Dhruv Bhavin Shah**
GitHub: [archi-13](https://github.com/archi-13)

