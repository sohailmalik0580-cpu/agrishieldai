import requests
import pandas as pd
from pathlib import Path

# Approximate coordinates for Bahawalpur city
latitude = 29.3956
longitude = 71.6836

start_date = "20230101"
end_date = "20251231"

parameters = "T2M,RH2M,WS10M,PRECTOTCORR"

url = "https://power.larc.nasa.gov/api/temporal/daily/point"

params = {
    "parameters": parameters,
    "community": "AG",
    "longitude": longitude,
    "latitude": latitude,
    "start": start_date,
    "end": end_date,
    "format": "JSON",
    "time-standard": "UTC",
}

response = requests.get(url, params=params, timeout=60)
response.raise_for_status()

data = response.json()
weather = data["properties"]["parameter"]

df = pd.DataFrame(weather)
df.index.name = "date"
df = df.reset_index()

df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")

output_folder = Path("data/raw")
output_folder.mkdir(parents=True, exist_ok=True)

output_file = output_folder / "bahawalpur_weather.csv"
df.to_csv(output_file, index=False)

print("Weather data downloaded successfully.")
print(df.head())
print("Saved to:", output_file)