import yfinance as yf
from neural_network import NeuralNetwork

#Get the stock data for a given ticker symbol
def get_stock_data(ticker):
    stock = yf.Ticker(ticker)
    data = stock.history(period="1y")
    return data

#Preparing the stock data to be used as input for the RNN
def prepare_features(data):
    daily_changes = data[["Close", "Volume"]].pct_change().dropna()
    features =[]
    for i in range(len(daily_changes)):
        row = daily_changes.iloc[i]
        price_change = row["Close"]
        volume_change = row["Volume"]
        features.append([price_change, volume_change])
    return features

#Creating training Examples; using previous days windows to predict the next days return
def create_training_examples(features, window_size):
    examples = []
    for i in range(len(features) - window_size):
        input_window = features[i:i + window_size]
        target = features[i + window_size][0]  # Predicting the next day's price change
        examples.append((input_window, target))
    return examples


#Don't write anything below ts line
def main():
   #I lowk want to implement a feature before training the RNN, which is to get the stock data for a given ticker symbol, prepare the features, and create training examples.
   network = NeuralNetwork(inputSize=2, hiddenSize=5, outputSize=1)

   while True:
            ticker = input("Enter a stock ticker symbol (or 'exit' to quit): ")
            if ticker.lower() == 'exit':
                break
            if ticker == "":
                continue
            data = get_stock_data(ticker)
            if data.empty:
                print(f"No data found for ticker symbol: {ticker}")
                continue
            features = prepare_features(data)
            trainingExamples = create_training_examples(features, window_size=5)
            print(f"Prepared {len(trainingExamples)} training examples for ticker symbol: {ticker}")
            
         


if __name__ == "__main__":
    main()