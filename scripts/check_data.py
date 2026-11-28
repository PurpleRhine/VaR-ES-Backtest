import matplotlib.pyplot as plt

from riskengine.data import download_prices, load_prices

TICKER = "^GSPC"  # S&P 500, oder z.B. "^GDAXI" für den DAX

# Beim ersten Mal gibt es noch keine CSV: dann herunterladen, sonst die gespeicherte Datei laden
try:
    prices = load_prices(TICKER)
except FileNotFoundError:
    prices = download_prices(TICKER)


dates = prices.index
values = prices.to_numpy()

plt.figure(figsize=(10, 4))
plt.semilogy(dates, values)  # line plot with log y axis
plt.xlabel("Date")
plt.ylabel("Index level")
plt.grid(alpha=0.5)
plt.show()
