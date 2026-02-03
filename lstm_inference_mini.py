import torch
import torch.nn as nn
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta

# Device setup
device = torch.device("mps" if torch.backends.mps.is_available() else 
                     "cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ============================================================================
# MODEL
# ============================================================================

class LSTMStockPredictor(nn.Module):
    def __init__(self, input_size=5, hidden_size=32, num_layers=1, dropout=0.3):
        super(LSTMStockPredictor, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                           dropout=dropout if num_layers > 1 else 0, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
    
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

# ============================================================================
# LOAD MODEL
# ============================================================================

print("Loading model...")
checkpoint = torch.load("lstm_stock_model.pth", map_location=device, weights_only=False)

model = LSTMStockPredictor()
model.load_state_dict(checkpoint['model_state_dict'])
model = model.to(device)
model.eval()

scaler = checkpoint['scaler']
close_scaler = checkpoint['close_scaler']
seq_len = checkpoint['sequence_length']

print("Model loaded!")

# ============================================================================
# PREDICT FUNCTION
# ============================================================================

def predict(ticker, days=5):
    """Predict stock price"""
    
    # Download data
    end = datetime.now()
    start = end - timedelta(days=seq_len * 2)
    data = yf.download(ticker, start=start.strftime('%Y-%m-%d'), 
                      end=end.strftime('%Y-%m-%d'), progress=False)
    
    current_price = data['Close'].iloc[-1].item()
    features = data[['Open', 'High', 'Low', 'Close', 'Volume']].values.copy()
    
    predictions = []
    
    for _ in range(days):
        # Prepare input
        seq = scaler.transform(features[-seq_len:])
        x = torch.tensor(seq.reshape(1, seq_len, 5), dtype=torch.float32).to(device)
        
        # Predict
        with torch.no_grad():
            pred = model(x)
            price = close_scaler.inverse_transform(pred.cpu().numpy())[0][0]
        
        predictions.append(price)
        
        # Update features
        avg_vol = np.mean(features[-10:, 4])
        features = np.vstack([features, [[price, price, price, price, avg_vol]]])
    
    # Display
    print(f"\n{ticker} Prediction:")
    print(f"Current: ${current_price:.2f}")
    print(f"Next Day: ${predictions[0]:.2f} ({((predictions[0]-current_price)/current_price*100):+.2f}%)")
    print(f"Day {days}: ${predictions[-1]:.2f} ({((predictions[-1]-current_price)/current_price*100):+.2f}%)")
    
    return predictions

# ============================================================================
# TEST
# ============================================================================

predict("AAPL", days=5)
predict("GOOGL", days=5)
predict("TSLA", days=5)