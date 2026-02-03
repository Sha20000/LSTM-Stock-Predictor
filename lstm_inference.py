import torch
import torch.nn as nn
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta

device = torch.device("cpu")
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.mps.is_available():
    device = torch.device("mps")


print("Using device:", device)


# Define LSTM model
class LSTMStockPredictor(nn.Module):
    def __init__(self, input_size=5, hidden_size=32, num_layers=2, dropout=0.3):
        super(LSTMStockPredictor, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        self.fc = nn.Linear(hidden_size, 1)
    
    def forward(self, x):
        lstm_out, (hidden, cell) = self.lstm(x)
        last_output = lstm_out[:, -1, :]
        prediction = self.fc(last_output)
        return prediction

#LOAD MODEL

print("\nLoading model...")
model_path = "./lstm_stock_model.pth"


checkpoint = torch.load(model_path, map_location=device, weights_only=False)

sequence_length = checkpoint.get('sequence_length', 60)
feature_columns = checkpoint.get('feature_columns', ['Open', 'High', 'Low', 'Close', 'Volume'])
input_size = len(feature_columns)

model = LSTMStockPredictor(
    input_size=input_size,
    hidden_size=32,
    num_layers=1,
    dropout=0.3
)

model.load_state_dict(checkpoint['model_state_dict'])
model = model.to(device)

model.eval()

#Get scalers
scaler = checkpoint['scaler']
close_scaler = checkpoint.get('close_scaler', scaler)

print("Model loaded from", model_path)
print(f"Input features: {input_size} ({', '.join(feature_columns)})")
print(f"Sequence length: {sequence_length}")

#PREDICTION FUNCTION

def predict_stock(ticker, days_ahead=5):

    print(f"\nFetching data for {ticker}...")

    end_date = datetime.now()
    start_date = end_date - timedelta(days=sequence_length*2)

    stock_data = yf.download(
        ticker,
        start=start_date.strftime('%Y-%m-%d'),
        end=end_date.strftime('%Y-%m-%d'),
        progress=False
    )

    if len(stock_data) == 0:
        print("No data found for ticker:", ticker)
        return
    
    print(f"Downloaded {len(stock_data)} days of data.")

    #Get current price
    current_price = stock_data['Close'].iloc[-1].item()

    current_date = stock_data.index[-1]



    print(f"Current price : ${current_price:.2f}")
    print(f"Current date: {current_date.strftime('%Y-%m-%d')}")

    #Prepare features
    features = stock_data[feature_columns].values.copy()

    #Make predictions
    predictions = []
    dates = []

    for day in range(days_ahead):

        last_sequence = features[-sequence_length:]

        scaled_sequence = scaler.transform(last_sequence)

        #Create tensor 
        input_tensor = torch.tensor(
            scaled_sequence.reshape(1, sequence_length, input_size),
            dtype=torch.float32
        ).to(device)

        #Predict
        with torch.no_grad():
            scaled_pred = model(input_tensor)
            next_price = close_scaler.inverse_transform(scaled_pred.cpu().numpy())[0][0]

        predictions.append(next_price)

        #Generate next date
        next_date = current_date + timedelta(days=day+1)
        dates.append(next_date)

        #Update features with predicted price
        avg_volumes = np.mean(features[-10:, 4])
        new_row = np.array([next_price,next_price,next_price,next_price,avg_volumes])
        features = np.vstack([features, new_row])


#Display results

    print(f"\n{'='*70}")
    print(f"PREDICTIONS FOR {ticker}")
    print(f"{'='*70}")            

    print(f"\nCurrent Price: ${current_price:.2f}")
    print(f"Next Day Predictions: ${predictions[0]:.2f}")

    change = predictions[0] - current_price
    change_pct = (change / current_price) * 100
    print(f" Expected Change: ${change:.2f} ({change_pct:.2f}%)")

    if change > 0: 
        print("Predicted Trend: 📈 Upward")
    else:
        print("Predicted Trend: 📉 Downward")    

    print(f"\n{days_ahead}-Day Forecast:")
    print(f"{'Date':<15} {'Price':<15} {'Change':<15} {'Change %':<15}")
    print("-" * 60)

    prev_price = current_price
    for i, (date, price) in enumerate(zip(dates, predictions)):
            day_change = price - prev_price
            day_change_pct = (day_change / prev_price) * 100
            
            print(f"{date.strftime('%Y-%m-%d'):<15} ${price:<14.2f} ${day_change:+14.2f} {day_change_pct:+14.2f}%")
            prev_price = price
        
    total_change = predictions[-1] - current_price
    total_change_pct = (total_change / current_price) * 100
        
    print("-" * 60)
    print(f"Overall Change: ${total_change:+.2f} ({total_change_pct:+.2f}%)")

    return predictions,dates

# TEST PREDICTIONS
# ============================================================================

print("\n" + "="*70)
print("TESTING PREDICTIONS")
print("="*70)

# Test 1: Apple
predict_stock("AAPL", days_ahead=5)

# Test 2: Google
predict_stock("GOOGL", days_ahead=5)

# Test 3: Tesla
predict_stock("TSLA", days_ahead=3)
    
