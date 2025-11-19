import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
from sklearn.preprocessing import StandardScaler
import joblib




device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


df = pd.read_csv("cleandata/merge2_1.csv",encoding='MacRoman')

                                                                             
feature = df.iloc[:,0:12].values.astype("float32")
target = df["PM2.5"].values.astype("float32")



# #  拆分前先分好訓練與驗證集
# train_size = int(len(feature) * 0.67)
# train_feature, val_feature = feature[:train_size], feature[train_size:]
# train_target, val_target = target[:train_size], target[train_size:]

# # 僅用訓練集做 fit
# scaler_feature = StandardScaler().fit(train_feature)
# scaler_target = StandardScaler().fit(train_target.reshape(-1, 1))

# # 用訓練集的統計量轉換兩者
# train_feature_scaled = scaler_feature.transform(train_feature)
# val_feature_scaled = scaler_feature.transform(val_feature)

# train_target_scaled = scaler_target.transform(train_target.reshape(-1, 1)).flatten()
# val_target_scaled = scaler_target.transform(val_target.reshape(-1, 1)).flatten()

train_size = int(len(feature) * 0.9) 
train_feature, val_feature = feature[:train_size], feature[train_size:] #切分訓練驗證
train_target, val_target = target[:train_size], target[train_size:] #切分訓練驗證答案


#資料標準化
scaler_feature = StandardScaler()
scaler_target = StandardScaler()

feature_scaled = scaler_feature.fit_transform(train_feature) #訓練標準化
target_scaled = scaler_target.fit_transform(train_target.reshape(-1, 1)).flatten() #訓練答案標準化
train_feature = feature_scaled
train_target  = target_scaled

val_feature_scaled = scaler_feature.transform(val_feature)
val_target_scaled  = scaler_target.transform(val_target.reshape(-1,1)).flatten()
val_feature = val_feature_scaled
val_target = val_target_scaled 




def create_sequences(feature, target, lookback):
    """
    建立LSTM需要的序列資料
    features: 特徵資料 (n_samples, n_features)
    target: 目標資料 (n_samples,)
    lookback: 序列長度（用過去多少個時間點預測下一個）
    """
    X, y = [], []
    
    #numpy.array len(feature)會取第一個維度也就是(6482)

    for i in range(len(feature) - lookback):
        # 取過去sequence_length個時間點的特徵
        X.append(feature[i:i + lookback])
        # 預測下一個時間點的目標值
        y.append(target[i + lookback])
    
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

lookback =24
train_input,train_answer= create_sequences(train_feature, train_target, lookback)
val_input,val_answer= create_sequences(val_feature, val_target, lookback)
train_input = train_input.to(device)
train_answer = train_answer.to(device)
val_input = val_input.to(device)
val_answer = val_answer.to(device)

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout=0.5):
        super(LSTMModel, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM層
        self.lstm = nn.LSTM(
            input_size=input_size,      # 特徵數
            hidden_size=hidden_size,    # 隱藏層大小
            num_layers=num_layers,      # LSTM層數
            batch_first=True,           # 輸入形狀 (batch, seq, feature)
            dropout=dropout if num_layers > 1 else 0
        )
        self.relu = nn.ReLU()
        # 全連接層
        self.fc = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # 初始化隱藏狀態
        batch_size = x.size(0)
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(x.device)
        
        # LSTM前向傳播
        lstm_out, _ = self.lstm(x, (h0, c0))
        
        # 只取最後一個時間步的輸出
        last_output = lstm_out[:, -1, :]
        
        # Dropout
        # last_output = self.relu(last_output)
        last_output = self.dropout(last_output)
        
        # 全連接層
        prediction = self.fc(last_output)
        
        return prediction

input_size = feature.shape[-1]
hidden_size = 64       # 隱藏層大小
num_layers = 2                  # LSTM層數
output_size = 1                    # 輸出維度（預測一個值）
dropout = 0.5

model = LSTMModel(input_size, hidden_size, num_layers, output_size, dropout)
model = model.to(device)


loss_fn = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.0002, weight_decay=1e-5)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=50, factor=0.8)


n_epochs = 80
batch_size = 72

loader = data.DataLoader(data.TensorDataset(train_input, train_answer), shuffle=True, batch_size=batch_size)
train_loss_array = []
val_loss_array = []

for epoch in range(n_epochs):
    model.train()
    epoch_train_loss = 0
    num_batches = 0

    for input_batch, answer_batch in loader:
        y_pred = model(input_batch)
        loss = loss_fn(y_pred.squeeze(), answer_batch)

        optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        num_batches += 1
        epoch_train_loss += loss.item()
    avg_train_loss = epoch_train_loss / num_batches

    #val
    model.eval()
    with torch.no_grad():
        y_pred = model(val_input)
        val_loss = loss_fn(y_pred.squeeze(),val_answer).item()

    train_loss_array.append(avg_train_loss)
    val_loss_array.append(val_loss)

    scheduler.step(val_loss)

    if epoch % 10 == 0:
        # print("Epoch %d: train_loss %.4f, val_loss %.4f" % (epoch, train_loss, val_loss))
        print(f"Epoch {epoch}: avg_train_loss {avg_train_loss:.4f}, val_loss {val_loss:.4f}")
torch.save(model.state_dict(), "6hr.pth")
joblib.dump(scaler_feature, "scaler/scaler_feature.pkl")
joblib.dump(scaler_target, "scaler/scaler_target.pkl")


plt.figure(figsize=(10, 6))
plt.plot(train_loss_array, label='Training Loss', linewidth=2)
plt.plot(val_loss_array, label='Validation Loss', linewidth=2)
plt.title('Training and Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss (MSE)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()



df_test = pd.read_csv("cleandata/test1.csv",encoding="MacRoman")

test_feature = df_test.iloc[:,0:12].values.astype("float32")
test_target = df_test["PM2.5"].values.astype("float32")


test_feature_scaled = scaler_feature.transform(test_feature)
test_target_scaled = scaler_target.transform(test_target.reshape(-1, 1)).flatten()

x_test, y_test = create_sequences(test_feature_scaled, test_target_scaled, lookback=lookback)
x_test = x_test.to(device)
y_test = y_test.to(device)

model.eval()
with torch.no_grad():
    pred = model(x_test)
    
    # 將結果移回CPU並轉換為numpy
pred_cpu = pred.squeeze().cpu().numpy()
y_test_cpu = y_test.cpu().numpy()
    
    # 反標準化以獲得真實值
pred_real = scaler_target.inverse_transform(pred_cpu.reshape(-1, 1)).flatten()
y_test_real = scaler_target.inverse_transform(y_test_cpu.reshape(-1, 1)).flatten()
    
    # 繪製預測結果
plt.figure(figsize=(12, 6))
plt.plot(pred_real, c="b", label="Predicted", linewidth=2)
plt.plot(y_test_real, c="g", label="Actual", linewidth=2)
plt.title('PM2.5 Prediction vs Actual')
plt.xlabel('Time Steps')
plt.ylabel('PM2.5')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
    
    # 計算評估指標
mse = np.mean((pred_real - y_test_real) ** 2)
rmse = np.sqrt(mse)
mae = np.mean(np.abs(pred_real - y_test_real))
    
print(f"測試集評估結果:")
print(f"MSE: {mse:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"MAE: {mae:.4f}")