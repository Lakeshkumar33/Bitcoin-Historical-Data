import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import math


class CNN1D(nn.Module):

  def __init__(self, output_size=3):
    super().__init__()

    self.network = nn.Sequential(
        nn.Conv1d(in_channels=1, out_channels=64, kernel_size=3, padding=0),
        nn.Tanh(),

        nn.Conv1d(in_channels=64, out_channels=32, kernel_size=3, padding=0),
        nn.Tanh(),

        nn.MaxPool1d(kernel_size=2, stride=2),
        nn.Flatten(),
        nn.Linear(32 * 28, 64),
        nn.Tanh(),
        nn.Linear(64, output_size))

  def forward(self, x):
    x = self.network(x)
    return x

class RNNModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(RNNModel, self).__init__()
        self.hidden_size = hidden_size
        self.rnn = nn.RNN(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = x.unsqueeze(-1)
        rn_out, hidden_size = self.rnn(x)
        out = self.fc(rn_out[:, -1, :])
        return out

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = x.unsqueeze(-1)
        lstm_out, (hidden_size, cell_n) = self.lstm(x)
        out = self.fc(lstm_out[:, -1, :])
        return out

class TransformerModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, output_size=3):
        super().__init__()

        self.embed_dim = 64
        self.input_projection = nn.Linear(1, self.embed_dim)


        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim, nhead=4,
            dim_feedforward=hidden_size,
            batch_first=True,)

        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

        self.fc = nn.Linear(self.embed_dim, output_size)

    def forward(self, x):
      if len(x.shape) == 2:
        x = x.unsqueeze(-1)

        x = self.input_projection(x)
        x = self.transformer(x)
        out = x[:, -1, :]
        predictions = self.fc(out)
        return predictions


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.title("Bitcoin Price Multi-Model Predictor")
st.markdown("Predict future Bitcoin prices using advanced DL Models")

try:
    scaler_DL = joblib.load(os.path.join(BASE_DIR, 'scaler_DL.joblib'))
    trained_models = joblib.load(os.path.join(BASE_DIR, 'all_trained_models.pkl'))
    # Load the actual last 60 prices
    last_60_prices_data = joblib.load(os.path.join(BASE_DIR, 'last_60_prices.joblib'))
except FileNotFoundError:
    st.error("Model or scaler file missing. Please ensure 'scaler_DL.joblib', 'all_trained_models.pkl', and 'last_60_prices.joblib' are in the same directory as the Streamlit app.")
    st.stop()

st.sidebar.title("Select ML Model")
active_model_type = st.sidebar.radio("Choose Model:", ["CNN1D Model", "RNN Model", "LSTM Model", "Transformer Model"])

model_clean_name = active_model_type.split(" ")[0]

st.header(f"{active_model_type} Forecasting Center")
st.write(f"Displaying target outputs for multiple horizons using the {model_clean_name} network.")

with st.form("comprehensive_time_series_form"):
    st.subheader("Step 1: Input Recent Historical Matrix Sequence")

    # Use the actual last 60 prices from the dataset
    default_prices = ", ".join([str(round(p, 2)) for p in last_60_prices_data[::-1]])
    user_input_sequence = st.text_area(
        "Paste Last 60 Days Bitcoin Closing Prices (Latest Day/ Price First):",
        value=default_prices,
        height=100,
        help="Input exactly 60 pricing digits separated cleanly by commas.")

    submit_button = st.form_submit_button(label=f"Generate {model_clean_name} Forecasts")

if submit_button:
    try:
        raw_prices = np.array([float(x.strip()) for x in user_input_sequence.split(",")])

        if len(raw_prices) != 60:
            st.error(f"Dimension Mismatch Error: You entered {len(raw_prices)} items. You must provide exactly 60 numbers")
        else:
            with st.spinner(f"Retrieving forecast distribution for {model_clean_name}..."):

                last_actual_price = raw_prices[0]
                current_time_anchor = pd.Timestamp("2024-03-24") # Assuming this is the date for the last_actual_price

                raw_prices_chronological = raw_prices[::-1]

                scaled_features = scaler_DL.transform(raw_prices_chronological.reshape(-1, 1))

                scaled_input_row = scaled_features.flatten().reshape(1, -1)

                input_tensor = torch.tensor(scaled_input_row, dtype=torch.float32)

                st.markdown("----")
                st.subheader(f"Future Pricing Forecast Layout Outputs - {model_clean_name}")

                col_1d, col_3d, col_7d = st.columns(3)

                # ── 1-Day Forecast Column ─
                with col_1d:
                    st.info("**1-Day Ahead Forecast**")

                    key_1d = None
                    for k in trained_models.keys():
                        if model_clean_name.lower() in k.lower() and "1-day" in k.lower():
                            key_1d = k
                            break

                    if key_1d and key_1d in trained_models:
                        model_instance = trained_models[key_1d]

                        if isinstance(model_instance, torch.nn.Module):
                            model_instance.eval()
                            with torch.no_grad():
                                if model_clean_name == "CNN1D":
                                    cnn_input_tensor = input_tensor.unsqueeze(1) # Add channel dimension
                                    pred_1d_scaled = model_instance(cnn_input_tensor).numpy().flatten()[0]
                                else:
                                    pred_1d_scaled = model_instance(input_tensor).numpy().flatten()[0]
                        else:
                            pred_1d_scaled = np.array(model_instance).flatten()[0]

                        pred_1d_usd = scaler_DL.inverse_transform(np.array([[pred_1d_scaled]])).flatten()[0]

                        change_1d = pred_1d_usd - last_actual_price
                        pct_1d = (change_1d / last_actual_price) * 100
                        target_date_1d = current_time_anchor + pd.Timedelta(days=1)

                        st.metric(label=f"Target Date: {target_date_1d.strftime('%Y-%m-%d')} (Day+1)",
                                  value=f"${pred_1d_usd:,.2f}", delta=change_1d)

                        if change_1d > 0:
                            direction_1d = f'<span style="color:green; font-size:24px; font-weight:bold;">Direction: ▲ Up ({pct_1d:+.2f}%)</span>'
                        elif change_1d < 0:
                            direction_1d = f'<span style="color:red; font-size:24px; font-weight:bold;">Direction: ▼ Down ({pct_1d:+.2f}%)</span>'
                        else:
                            direction_1d = '<span style="color:gray; font-size:24px; font-weight:bold;">Direction: ↔ No Change</span>'
                        
                        st.markdown(direction_1d, unsafe_allow_html=True)
                    else:
                        st.warning(f" No 1-Day records found inside file matching '{model_clean_name}'.")

                # ── 3-Day Forecast Column ──
                with col_3d:
                    st.success("**3-Day Ahead Forecast**")
                    key_3d = None
                    for k in trained_models.keys():
                        if model_clean_name.lower() in k.lower() and "3-day" in k.lower():
                            key_3d = k
                            break

                    if key_3d and key_3d in trained_models:
                        model_instance = trained_models[key_3d]

                        if isinstance(model_instance, torch.nn.Module):
                            model_instance.eval()
                            with torch.no_grad():
                                if model_clean_name == "CNN1D":
                                    cnn_input_tensor = input_tensor.unsqueeze(1)
                                    preds_3d_scaled = model_instance(cnn_input_tensor).numpy().flatten()
                                else:
                                    preds_3d_scaled = model_instance(input_tensor).numpy().flatten()
                        else:
                            preds_3d_scaled = np.array(model_instance).flatten()

                        preds_3d_usd = scaler_DL.inverse_transform(preds_3d_scaled.reshape(-1, 1)).flatten()

                        idx_to_display = 2
                        if idx_to_display < len(preds_3d_usd):
                            pred_val = preds_3d_usd[idx_to_display]
                            change_val = pred_val - last_actual_price
                            pct_val = (change_val / last_actual_price) * 100
                            target_date_3d = current_time_anchor + pd.Timedelta(days=idx_to_display + 1)

                            st.metric(label=f"Target Date: {target_date_3d.strftime('%Y-%m-%d')} (Day +{idx_to_display + 1})",
                                      value=f"${pred_val:,.2f}", delta=change_val)
                            
                            if change_val > 0:
                                direction_3d = f'<span style="color:green; font-size:24px; font-weight:bold;">Direction: ▲ Up ({pct_val:+.2f}%)</span>'
                            elif change_val < 0:
                                direction_3d = f'<span style="color:red; font-size:24px; font-weight:bold;">Direction: ▼ Down ({pct_val:+.2f}%)</span>'
                            else:
                                direction_3d = '<span style="color:gray; font-size:24px; font-weight:bold;">Direction: ↔ No Change</span>'
                            
                            st.markdown(direction_3d, unsafe_allow_html=True)
                        else:
                            st.warning(f"Not enough prediction days for Day +{idx_to_display + 1} forecast.")
                    else:
                        st.warning(f" No 3-Day records found inside file matching '{model_clean_name}'.")

                # ── 7-Day Forecast Column ──
                with col_7d:
                    st.warning("**7-Day Ahead Forecast**")

                    key_7d = None
                    for k in trained_models.keys():
                        if model_clean_name.lower() in str(k).lower() and "7-day" in str(k).lower():
                            key_7d = k
                            break

                    if key_7d and key_7d in trained_models:
                        model_instance = trained_models[key_7d]

                        if isinstance(model_instance, torch.nn.Module):
                            model_instance.eval()
                            with torch.no_grad():
                                if model_clean_name == "CNN1D":
                                    cnn_input_tensor = input_tensor.unsqueeze(1)
                                    preds_7d_scaled = model_instance(cnn_input_tensor).numpy().flatten()
                                else:
                                    preds_7d_scaled = model_instance(input_tensor).numpy().flatten()
                        else:
                            preds_7d_scaled = np.array(model_instance).flatten()

                        preds_7d_usd = scaler_DL.inverse_transform(preds_7d_scaled.reshape(-1, 1)).flatten()

                        idx_7d_display = 6 # Day +7
                        if idx_7d_display < len(preds_7d_usd):
                            pred_val_7d = preds_7d_usd[idx_7d_display]
                            change_val_7d = pred_val_7d - last_actual_price
                            pct_val_7d = (change_val_7d / last_actual_price) * 100
                            target_date_7d = current_time_anchor + pd.Timedelta(days=idx_7d_display + 1)

                            st.metric(label=f"Target Date: {target_date_7d.strftime('%Y-%m-%d')} (Day +{idx_7d_display + 1})",
                                      value=f"${pred_val_7d:,.2f}", delta=change_val_7d)
                            
                            if change_val_7d > 0:
                                direction_7d = f'<span style="color:green; font-size:24px; font-weight:bold;">Direction: ▲ Up ({pct_val_7d:+.2f}%)</span>'
                            elif change_val_7d < 0:
                                direction_7d = f'<span style="color:red; font-size:24px; font-weight:bold;">Direction: ▼ Down ({pct_val_7d:+.2f}%)</span>'
                            else:
                                direction_7d = '<span style="color:gray; font-size:24px; font-weight:bold;">Direction: ↔ No Change</span>'
                            
                            st.markdown(direction_7d, unsafe_allow_html=True)
                        else:
                            st.warning(f"Not enough prediction days for Day +{idx_7d_display + 1} forecast.")
                    else:
                        st.warning(f" No 7-Day records found inside file matching '{model_clean_name}'.")

    except ValueError:
        st.error("Input Format Error: Please ensure you pasted only numeric characters separated cleanly by commas.")