from flask import Flask, render_template, request,jsonify
from flask_cors import CORS
import torch 
import torch.nn as nn
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import os 

app = Flask(__name__, static_folder='static',template_folder='templates')
CORS(app)

# Device setup
device = torch.device("cpu")
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.mps.is_available():
    device = torch.device("mps")

print("Using device:", device)


class LSTMStockPredictor(nn.Module):
    def __init__(self, input_size=5, hidden_size=32, num_layers=1, dropout=0.3):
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

model = LSTMStockPredictor()
model.load_state_dict(checkpoint['model_state_dict'])
model = model.to(device)
model.eval()

scaler = checkpoint['scaler']
close_scaler = checkpoint['close_scaler']
seq_len = checkpoint['sequence_length']
features = ['Open', 'High', 'Low', 'Close', 'Volume']

print("Model loaded!")

#Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])

def predict():
    try:
        data = request.json
        ticker = data.get('ticker', 'AAPL').upper()
        days = int(data.get('days', 5))

        #Download data
        end_date = datetime.now()
        start = end_date - timedelta(seq_len*3)
        stock_data = yf.download(ticker, start=start.strftime('%Y-%m-%d'), end=end_date.strftime('%Y-%m-%d'),progress=False)

        if len(stock_data) == 0:
            return jsonify({'error': 'No data found for the given ticker symbol.'}), 400
        
        current_price = float(stock_data['Close'].iloc[-1])
        current_date = stock_data.index[-1].strftime('%Y-%m-%d')

        #Make predictions
        feat = stock_data[features].values.copy()
        predictions = []
        dates = []

        for i in range(days):
            seq = scaler.transform(feat[-seq_len:])
            x = torch.tensor(seq.reshape(1,seq_len,len(features)), dtype=torch.float32).to(device)

            with torch.no_grad():
                pred = model(x)
                price = float(close_scaler.inverse_transform(pred.cpu().numpy())[0,0])

            predictions.append(price)
            dates.append((stock_data.index[-1]+timedelta(days=i+1)).strftime('%Y-%m-%d'))

            avg_vol = np.mean(feat[-10:,4])
            feat = np.vstack([feat, [price, price, price, price, avg_vol]])

        #Calculate changes
        next_change = predictions[0] - current_price
        final_change = predictions[-1] - current_price

        response = {
            'success': True,
            'ticker': ticker,
            'current_price': round(float(current_price), 2),
            'current_date': current_date,
            'next_day': {
                'price': round(float(predictions[0]), 2),
                'change': round(float(next_change), 2),
                'change_pct': round(float(next_change/current_price)*100, 2)
            },
            'final': {
                'price': round(float(predictions[-1]), 2),
                'change': round(float(final_change), 2),
                'change_pct': round(float(final_change/current_price)*100, 2)
            },
            'trend': 'bullish' if final_change > 0 else 'bearish',
            'predictions': [
                {
                    'date': d,
                    'price': round(float(p), 2),
                    'change': round(float(p - (current_price if i == 0 else predictions[i-1])), 2),
                    'change_pct': round(float((p - (current_price if i == 0 else predictions[i-1])) / 
                                             (current_price if i == 0 else predictions[i-1])) * 100, 2)
                }
                for i, (d, p) in enumerate(zip(dates, predictions))
            ],
            'historical': {
                'dates': [d.strftime('%Y-%m-%d') for d in stock_data.index[-60:]],
                'prices': [round(float(p), 2) for p in stock_data['Close'].values[-60:]]
            }
        }
        return jsonify(response)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    os.makedirs('templates', exist_ok=True)
    print("\n🚀 Server starting at http://localhost:4001\n")
    app.run(debug=True, host='0.0.0.0', port=4001)
