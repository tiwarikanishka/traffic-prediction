
import pandas as pd
import json
import urllib.request
import urllib.error

# Load the traffic dataset
df = pd.read_csv("data/processed/traffic_clean.csv")

# Convert timestamp column into datetime format
df["timestamp"] = pd.to_datetime(df["timestamp"])

# Select 61 readings for Chandigarh Road
start = pd.Timestamp("2026-11-01 00:10:00")
end = pd.Timestamp("2026-11-01 01:10:00")

df = df[
   (df["road_segment"] == "Pakhowal Road") &
    (df["timestamp"] >= start) &
    (df["timestamp"] <= end)
]

# Keep only the fields required by the API
readings = df[
    [
        "timestamp",
        "traffic_speed_kmph",
        "traffic_volume_1min",
        "road_occupancy_pct",
        "congestion_index"
    ]
].copy()

# Convert timestamps into the required format
readings["timestamp"] = readings["timestamp"].dt.strftime(
    "%Y-%m-%dT%H:%M:%S"
)

# Prepare the request
payload = {
    "location": "Chandigarh Road",
    "readings": readings.to_dict(orient="records")
}

print("Number of readings:", len(readings))
print("\nSending Live Mode request...")

data = json.dumps(payload).encode("utf-8")

request = urllib.request.Request(
    "http://127.0.0.1:8000/predict/readings",
    data=data,
    headers={"Content-Type": "application/json"},
    method="POST"
)

# Send request and display the response
try:
    with urllib.request.urlopen(request) as response:
        print("\nStatus:", response.status)
        print("Prediction:")
        print(json.dumps(
            json.loads(response.read().decode("utf-8")),
            indent=4
        ))

except urllib.error.HTTPError as error:
    print("\nStatus:", error.code)
    print(error.read().decode("utf-8"))

except urllib.error.URLError as error:
    print("\nConnection error:", error.reason)
    print("Check whether your FastAPI server is running.")
