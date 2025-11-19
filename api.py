import torch
import torch.nn as nn
import joblib
import numpy as np
from flask import Flask, request, jsonify

# ========== 1. 載入模型定義 ==========
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout=0.5):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        # self.relu = nn.ReLU()
        self.fc = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        lstm_out, _ = self.lstm(x, (h0, c0))
        last_output = lstm_out[:, -1, :]
        
        # last_output = self.relu(last_output)
        last_output = self.dropout(last_output)
        prediction = self.fc(last_output)
        return prediction

# ========== 2. 載入模型 & Scaler ==========
MODEL_PATH = "6hr.pth"
FEATURE_SCALER_PATH = "scaler/scaler_feature.pkl"
TARGET_SCALER_PATH = "scaler/scaler_target.pkl"

# 假設輸入12個feature
input_size = 12
hidden_size = 64
num_layers = 2
output_size = 1

model = LSTMModel(input_size, hidden_size, num_layers, output_size,dropout=0.5)
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

# 載入scaler

feature_scaler = joblib.load(FEATURE_SCALER_PATH)

target_scaler = joblib.load(TARGET_SCALER_PATH)


# ========== 3. 建立 Flask API ==========
#根據模型lookback 選擇傳入資料數量
app = Flask(__name__)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        features = data.get("features")

        # 檢查輸入
        if not features or not isinstance(features, list):
            return jsonify({"error": "Invalid input. Expecting JSON { 'features': [ ... ] }"}), 400

        # 標準化輸入
        X = np.array(features, dtype=np.float32)#.reshape(1, -1)
        X_scaled = feature_scaler.transform(X)
        X_scaled = np.expand_dims(X_scaled, axis=0)
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32)#.unsqueeze(1)  # (batch, seq_len=1, input_size)

        # 預測
        with torch.no_grad():
            y_pred_scaled = model(X_tensor).numpy()
            y_pred = target_scaler.inverse_transform(y_pred_scaled)

        result = float(y_pred.flatten()[0])
        return jsonify({"prediction": result})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)





