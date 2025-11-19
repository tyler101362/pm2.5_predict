import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
import json
import joblib

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout=0.5):
        super(LSTMModel, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        # self.relu = nn.ReLU()
        self.fc = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch_size = x.size(0)
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(x.device)
        
        lstm_out, _ = self.lstm(x, (h0, c0))
        last_output = lstm_out[:, -1, :]

        # last_output = self.relu(last_output)
        last_output = self.dropout(last_output)
        prediction = self.fc(last_output)
        return prediction

# 1️⃣ 建立模型架構並載入訓練好的權重
model = LSTMModel(input_size=12, hidden_size=64, num_layers=2, output_size=1, dropout=0.5)
model.load_state_dict(torch.load("lstm_pm25_3.pth"))
model.eval()



# df = pd.read_csv("merge2.csv", encoding="MacRoman")

# feature = df.iloc[:,0:12].values.astype("float32")
# target = df["PM2.5"].values.astype("float32")
# train_size = int(len(feature) * 0.9) 
# train_feature = feature[:train_size]
# train_target = target[:train_size]
# scaler_feature = StandardScaler().fit(train_feature)
# scaler_target = StandardScaler().fit(train_target.reshape(-1, 1))


FEATURE_SCALER_PATH = "scaler/scaler_feature.pkl"
TARGET_SCALER_PATH = "scaler/scaler_target.pkl"
feature_scaler = joblib.load(FEATURE_SCALER_PATH)
target_scaler = joblib.load(TARGET_SCALER_PATH)


# 2️⃣ 載入最新特徵資料
df_test = pd.read_csv("clean100.csv", encoding="MacRoman")
test_feature = df_test.iloc[:, 0:12].values.astype("float32")

# # 3️⃣ 特徵標準化 (假設使用訓練時的 scaler_feature)
test_feature_scaled = feature_scaler.transform(test_feature)

# 4️⃣ 取最後 lookback 筆作為輸入
lookback = 24
x_input = torch.tensor(test_feature_scaled[-lookback:], dtype=torch.float32).unsqueeze(0)  # shape: (1, lookback, features)

# 5️⃣ 推論下一小時 PM2.5
with torch.no_grad():
    pred_scaled = model(x_input)

# 6️⃣ 反標準化得到真實 PM2.5
pred_real = target_scaler.inverse_transform(pred_scaled.cpu().numpy().reshape(-1, 1)) # 如果沒有 target scaler，直接使用原始值

print(f"預測下一小時 PM2.5: {pred_real.item():.2f}")






# # 取你要的 12x12（前 24 行 × 前 12 欄）
# features = df_test.iloc[:24, :12].values.tolist()

# # 轉 JSON
# json_data = json.dumps({"features": features}, indent=None,separators=(',',':'))
# print(json_data)