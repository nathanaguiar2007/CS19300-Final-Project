import yfinance as yf
from neural_network import NeuralNetwork

#Getting stock data of a certain ticker, free mah boi jensen
def get_stock_data(ticker):
    stock = yf.Ticker(ticker)
    data = stock.history(period="1y")
    return data

#preparing all the features for the rnn unput
def prepare_features(data):
    daily_changes = data[["Close", "Volume"]].pct_change().dropna()
    features =[]
    for i in range(len(daily_changes)):
        row = daily_changes.iloc[i]
        price = row["Close"]
        volume = row["Volume"]
        features.append([price, volume])
    return features

#Gathering data 1 day at a time and returning a list of the examples
def create_training_examples(features, window_size):
    examples = []
    for i in range(len(features) - window_size):
        nextDay = i + window_size
        window = features[i:nextDay]
        target = features[nextDay][0]
        examples.append((window, target))
    return examples


#Don't write anything below ts line other than main
def main():
    #I lowk want to implement a feature before training the RNN, which is to get the stock data for a given ticker symbol, prepare the features, and create training examples.
    network = NeuralNetwork(inputSize=2, hiddenSize=5, outputSize=1)
    days = 5
    while True:
            ticker = input("Enter a stock ticker symbol (or 'exit' to quit): ")
            if ticker.lower() == 'exit':
                break
            data = get_stock_data(ticker)
            features = prepare_features(data)
            examples = create_training_examples(features, days)
            recentDays = features[-days:]
            nextReturn = network.forward(recentDays)[0]
            lastClose = data["Close"].iloc[-1]
            lastMove = features[-1][0]
            
            print(f"\nStock: {ticker}")
            print(f"Latest close: {lastClose:.2f}")
            print(f"Latest daily return: {lastMove:+.2%}")
            print(f"Prepared {len(examples)} training examples.")
            print(f"Next-day predicted return (untrained): {nextReturn:+.2%}\n")
         
if __name__ == "__main__":
    main()