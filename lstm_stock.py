import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import yfinance as yf
from datetime import datetime, timedelta
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


#Device Configuration

device = torch.device("cpu")
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.mps.is_available():
    device = torch.device("mps")

print(f"Using device: {device}")

print("\nDownloading stock data...")

# Download stock data

ticker = "AAPL"
start_date = "2020-01-01"
end_date = datetime.now().strftime("%Y-%m-%d")

print(f"Downloading{ticker} stock data from {start_date} to {end_date}...")
stock_data = yf.download(ticker, start=start_date, end=end_date)

print(f"\n Data shape:{stock_data.shape}")
print(f"Columns: {stock_data.columns.tolist()}")
print(f"First 5 rows")
print(stock_data.head())

#Use 'Close' prices for prediction
# prices = stock_data['Close'].values.reshape(-1, 1)
# print(f"\nPrices shape: {len(prices)}")

feature_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
features = stock_data[feature_columns].values

print(f"\nPrices shape: {features.shape}")
print(f"Using features: {feature_columns}")

closed_prices = stock_data['Close'].values.reshape(-1, 1)

# Normalize the data
print("\nNormalizing data...")

scaler = MinMaxScaler(feature_range=(0, 1))
scaled_features = scaler.fit_transform(features)

close_scaler = MinMaxScaler(feature_range=(0, 1))
scaled_close = close_scaler.fit_transform(closed_prices)

print(f"Original feature ranges:")
for i, col in enumerate(feature_columns):
    print(f"  {col}: ${features[:, i].min():.2f} - ${features[:, i].max():.2f}")

print(f"\nScaled range: {scaled_features.min():.4f} - {scaled_features.max():.4f}")


#Create sequence

def create_sequences(data,target, seq_length):

    X=[]
    y=[]

    for i in range(len(data)-seq_length):
        X.append(data[i:i+seq_length])
        y.append(target[i+seq_length])

    return np.array(X), np.array(y)   

sequence_length = 60 
X, y = create_sequences(scaled_features,scaled_close, sequence_length)

#Spilit data

train_size = int(len(X) * 0.8)

X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

print(f"\nTrain size:{len(X_train)}")
print(f"Test size: {len(X_test)}")


#Create Dataset and DataLoader

class StockDataset(Dataset):
    def __init__(self,X,y):

        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self,idx):
        return self.X[idx], self.y[idx]

train_dataset = StockDataset(X_train, y_train)
test_dataset = StockDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

#Define LSTM model

class LSTMStockPredictor(nn.Module):

    def __init__(self,input_size=1, hidden_size=64, num_layers=2, dropout=0.2):

        super(LSTMStockPredictor,self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        #LSTM Layers
        self.lstm = nn.LSTM(
            input_size = input_size,
            hidden_size = hidden_size,
            num_layers = num_layers,
            dropout = dropout if num_layers > 1 else 0,
            batch_first = True


        )

        self.fc = nn.Linear(hidden_size,1)

    def forward(self, x):

        lstm_out, (hidden, cell) = self.lstm(x)

        last_output = lstm_out[:,-1,:]

        prediction = self.fc(last_output)

        return prediction



print("\nInitializing model...")

model = LSTMStockPredictor(
    input_size=5,
    hidden_size=32,
    num_layers=1,
    dropout=0.3
)

model = model.to(device)

total_params = sum(p.numel() for p in model.parameters())
print(f"Total model parameters: {total_params}")

#Optimizer and loss function
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)

#Training loop

num_epochs = 50
train_losses = []
test_losses = []

#Improvemets 
best_test_loss = float('inf')
best_model_state = None
patience = 10
patience_counter = 0


print("\n" +"="*70)
print("TRAINING LSTM STOCK PRICE PREDICTOR")
print("="*70)

for epoch in range(num_epochs):

    model.train()
    train_loss = 0 

    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        #Forward pass
        predictions = model(X_batch)
        loss = criterion(predictions, y_batch)

        #backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    avg_train_loss = train_loss / len(train_loader)
    train_losses.append(avg_train_loss)    
    
    #Testing phase 

    model.eval()
    test_loss = 0

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)

            test_loss += loss.item()

    avg_test_loss = test_loss / len(test_loader)
    test_losses.append(avg_test_loss)

    if avg_test_loss < best_test_loss:
        best_test_loss = avg_test_loss
        best_model_state = model.state_dict()
        patience_counter = 0
    else:
        patience_counter += 1

    if patience_counter >= patience:
        print(f"\nEarly stopping at epoch {epoch+1}")
        print(f"Best Test Loss: {best_test_loss:.6f}")
        break        
    if(epoch+1)%5 ==0:
       print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {avg_train_loss:.6f}, Test Loss: {avg_test_loss:.6f}")   


#improvements: load best model state
if best_model_state is not None:
    model.load_state_dict(best_model_state)
    print("\nLoaded best model state from training.")

print("\nTraining complete.")

#Improvement: Save best model
torch.save({
    'model_state_dict':model.state_dict(),
    'scaler':scaler,
    'close_scaler':close_scaler,
    'sequence_length':sequence_length},
    'lstm_stock_model.pth'

)

print("\nModel saved as 'lstm_stock_model.pth'.")

#Make predictions
print("\nMaking predictions on test data...")
model.eval()

train_predictions = []
test_predictions = []

with torch.no_grad():

    for X_batch,_ in DataLoader(train_dataset,batch_size=32):
        X_batch = X_batch.to(device)
        pred = model(X_batch)
        train_predictions.extend(pred.cpu().numpy())

    for X_batch,_ in DataLoader(test_dataset,batch_size=32):
        X_batch = X_batch.to(device)
        pred = model(X_batch)
        test_predictions.extend(pred.cpu().numpy())


#Convert back to original scale
train_predictions = close_scaler.inverse_transform(train_predictions)
test_predictions = close_scaler.inverse_transform(test_predictions)
y_train_actual = close_scaler.inverse_transform(y_train)
y_test_actual = close_scaler.inverse_transform(y_test)


#Calculate performance metrics
print("\n"+"="*70)
print("Performance Metrics")
print("="*70)

train_rmse = np.sqrt(mean_squared_error(y_train_actual, train_predictions))
test_rmse = np.sqrt((mean_squared_error(y_test_actual, test_predictions)))

train_mae = mean_absolute_error(y_train_actual, train_predictions)
test_mae = mean_absolute_error(y_test_actual, test_predictions)

train_r2 = r2_score(y_train_actual, train_predictions)
test_r2 = r2_score(y_test_actual, test_predictions)

#MAPE(Mean Absolute Percentage Error)
train_mape = np.mean(np.abs((y_train_actual - train_predictions)/y_train_actual)) * 100
test_mape = np.mean(np.abs((y_test_actual - test_predictions)/y_test_actual)) * 100

print(f"\n Train Set")
print(f"RMSE: {train_rmse:.4f}")
print(f"MAE: {train_mae:.4f}")
print(f"R^2: {train_r2:.4f}")
print(f"MAPE: {train_mape:.4f}%")

print(f"\n Test Set")
print(f"RMSE: {test_rmse:.4f}")
print(f"MAE: {test_mae:.4f}")
print(f"R^2: {test_r2:.4f}")
print(f"MAPE: {test_mape:.4f}%")


#Visualizing results

plt.figure(figsize=(18,10))

plt.subplot(2,3,1)
plt.plot(train_losses, label='Train Loss')
plt.plot(test_losses, label='Test Loss')
plt.xlabel('Epoch')
plt.ylabel('MSE Loss')
plt.title('Training History')
plt.legend()
plt.grid(True)


#Train predictions

plt.subplot(2,3,2)
plt.plot(y_train_actual, label='Actual Prices', alpha=0.7)
plt.plot(train_predictions, label='Predicted Prices', alpha=0.7)
plt.xlabel('Time')
plt.ylabel(' Stock Price ($)')
plt.title(f'{ticker} - Training Set')
plt.legend()
plt.grid(True)

#Test predictions

plt.subplot(2,3,3)
plt.plot(y_test_actual, label='Actual Prices', alpha=0.7)
plt.plot(test_predictions, label='Predicted Prices', alpha=0.7)
plt.xlabel('Time')
plt.ylabel('Stock Price ($)')
plt.title(f'{ticker} - Test Set')
plt.legend()
plt.grid(True)


plt.subplot(2,3,4)
zoom_size = min(100, len(y_train_actual))
plt.plot(y_train_actual[-zoom_size:], label='Actual', marker='o', markersize=3, alpha=0.7)
plt.plot(train_predictions[-zoom_size:], label='Predicted', marker='s', markersize=3, alpha=0.7)
plt.xlabel('Time')
plt.ylabel('Stock Price ($)')
plt.title(f'{ticker} - Training Set (Last {zoom_size} days)')
plt.legend()
plt.grid(True)


plt.subplot(2,3,5)
plt.plot(y_test_actual, label='Actual', marker='o', markersize=4, alpha=0.7)
plt.plot(test_predictions, label='Predicted', marker='s', markersize=4, alpha=0.7)
plt.xlabel('Time')
plt.ylabel('Stock Price ($)')
plt.title(f'{ticker} - Test Set (Detailed)')
plt.legend()
plt.grid(True)


plt.subplot(2,3,6)
test_errors = y_test_actual.flatten() - test_predictions.flatten()
plt.hist(test_errors, bins=30, alpha=0.7, color='orange', edgecolor='black')
plt.xlabel('Prediction Error ($)')
plt.ylabel('Frequency')
plt.title('Test Set Error Distribution')
plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('lstm_stock_predictions.png', dpi=300, bbox_inches='tight')
print("\nPrediction plots saved as 'lstm_stock_predictions.png'.")
plt.show()













