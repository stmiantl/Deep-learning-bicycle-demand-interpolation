# Bicycle Demand Interpolation Project — README

## Overview
This project focuses on reconstructing missing hourly bicycle demand values using both traditional machine learning models and deep learning architectures. Since the task is interpolation rather than forecasting, models benefit from capturing temporal structure within the existing historical window.

The dataset contains hourly observations including weather features, temporal attributes, and historical counts of casual and registered riders. Missing values in the demand columns were caused by a database incident, and the goal of this project is to accurately estimate those missing entries.

## Methods

### Data Preparation
- Parsed datetime into hour and month features.
- Applied one-hot encoding to categorical features such as season, holiday, workingday, weather, hour, and month.
- Scaled numerical features (temperature, humidity, windspeed) using MinMaxScaler.
- Applied Box–Cox transformation to the target variables:
  - `casual_t` with λ = 0.3
  - `registered_t` with λ = 0.4

### Models Used
1. **Random Forest Regressor**  
   Serves as a strong nonlinear baseline but does not model temporal dependencies.

2. **Deep Neural Network (DNN)**  
   Slight improvement over Random Forest, capturing smoother nonlinear relationships.

3. **Bidirectional GRU**  
   Performance close to Random Forest, limited temporal modeling benefits in this context.

4. **Bidirectional LSTM**  
   Best-performing model. Processes sequences in both forward and backward directions, enabling it to leverage contextual information surrounding each timestamp. Well-suited for interpolation tasks where both past and future values matter.

## Results Summary
Using RMSE on reconstructed total demand (`count_pred_rc`):

- Random Forest: **~71.76**
- DNN: **~70.18**
- BiGRU: **~71.61**
- BiLSTM: **~68.13**

Bidirectional LSTM consistently outperformed all other models. Visual inspection of true vs. predicted demand confirmed smoother and more accurate predictions.

## Conclusion
The Bidirectional LSTM is the preferred model for interpolating missing bicycle demand values. Its ability to incorporate temporal context from both directions makes it more aligned with the structure of the problem compared to tabular models or feedforward networks. Even with a modest dataset, the BiLSTM demonstrated strong performance advantages and generated the most reliable estimates.

## File Structure
```
├── training_data.csv
├── test_data.csv
├── model_training_notebooks/
├── predictions/
│   ├── result_test_data_bilstm.csv
└── README.md
```

## How to Run
1. Load and preprocess training and test datasets.
2. Train the Bidirectional LSTM model using the prepared feature matrices.
3. Generate predictions for casual, registered, and total counts.
4. Export the final predictions to CSV.

## Dependencies
- Python 3.8+
- NumPy
- Pandas
- Scikit-learn
- TensorFlow / Keras
- SciPy
- Matplotlib / Seaborn (optional for visualization)

---

For additional improvements or extensions, consider experimenting with:
- multi-step sequence windows (e.g., 24-hour sequences)
- attention-based models
- hybrid tree–neural architectures
