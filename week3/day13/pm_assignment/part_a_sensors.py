import numpy as np

# -----------------------------------------------------------------------
# Part A: Sensor Array Analytics Dashboard
# 50 sensors × 24 hours × 3 metrics (temp, humidity, battery)
# -----------------------------------------------------------------------

rng = np.random.default_rng(seed=1313)

# Task 1 — generate dataset, shape (50, 24, 3)
# axis 0 = sensors, axis 1 = hours, axis 2 = metrics
temp     = rng.uniform(15, 45, size=(50, 24))   # Celsius
humidity = rng.uniform(20, 95, size=(50, 24))   # %
battery  = rng.uniform(10, 100, size=(50, 24))  # %

# stack along new axis=2 so shape becomes (50, 24, 3)
data = np.stack([temp, humidity, battery], axis=2)
print("Dataset shape:", data.shape)
print(f"Temp range   : {data[:,:,0].min():.1f} – {data[:,:,0].max():.1f} °C")
print(f"Humidity range: {data[:,:,1].min():.1f} – {data[:,:,1].max():.1f} %")
print(f"Battery range : {data[:,:,2].min():.1f} – {data[:,:,2].max():.1f} %")

# Task 2 — alert sensors: temp > 40 OR humidity > 90 in ANY hour
# boolean mask: (50, 24) for each condition, then OR, then .any(axis=1)
temp_alert     = data[:, :, 0] > 40      # shape (50, 24)
humidity_alert = data[:, :, 1] > 90      # shape (50, 24)
combined_alert = (temp_alert | humidity_alert).any(axis=1)  # shape (50,)
alert_sensors  = np.where(combined_alert)[0]
print(f"\nAlert sensors ({len(alert_sensors)} total): {alert_sensors}")

# Task 3 — per-sensor daily averages across all 24 hours
# axis=1 collapses the time dimension → result shape (50, 3)
daily_avg = data.mean(axis=1)
print(f"\nDaily averages shape: {daily_avg.shape}")
print("Sample (sensor 0)  :",
      f"temp={daily_avg[0,0]:.1f}°C  hum={daily_avg[0,1]:.1f}%  bat={daily_avg[0,2]:.1f}%")

# Task 4 — hour with highest average temperature across all sensors
# mean over sensors (axis=0) gives shape (24, 3); then take temp column
hourly_mean_temp = data[:, :, 0].mean(axis=0)   # shape (24,)
hottest_hour     = int(np.argmax(hourly_mean_temp))
print(f"\nHottest hour: {hottest_hour} ({hottest_hour}:00)  "
      f"avg temp = {hourly_mean_temp[hottest_hour]:.2f}°C")

# Task 5 — battery drain: first hour minus last hour per sensor
# data[:, 0, 2] = battery at hour 0, data[:, 23, 2] = battery at hour 23
battery_drain  = data[:, 0, 2] - data[:, 23, 2]   # shape (50,)
critical_drain = np.where(battery_drain > 50)[0]
print(f"\nBattery drain stats — mean: {battery_drain.mean():.1f}%  "
      f"max: {battery_drain.max():.1f}%")
print(f"Sensors with >50% drain ({len(critical_drain)} total): {critical_drain}")

# Task 6 — min-max normalize each metric to [0,1]
# min/max across all sensors and hours → shape (3,)
# need shape (1, 1, 3) to broadcast correctly against (50, 24, 3)
metric_min = data.min(axis=(0, 1), keepdims=True)   # shape (1, 1, 3)
metric_max = data.max(axis=(0, 1), keepdims=True)   # shape (1, 1, 3)
metric_range = metric_max - metric_min

# safe division — though with random data range will never be zero
normalized = (data - metric_min) / np.where(metric_range == 0, 1, metric_range)
print(f"\nNormalized data range: [{normalized.min():.4f}, {normalized.max():.4f}]")
print("Per-metric min after norm:", normalized.min(axis=(0,1)).round(4))
print("Per-metric max after norm:", normalized.max(axis=(0,1)).round(4))

# Task 7 — save daily averages as sensor_summary.csv
header = "temperature_avg,humidity_avg,battery_avg"
np.savetxt("sensor_summary.csv", daily_avg, delimiter=",",
           header=header, comments="", fmt="%.4f")
print(f"\nSaved sensor_summary.csv — {daily_avg.shape[0]} rows x {daily_avg.shape[1]} cols")

# quick sanity check on the saved file
loaded = np.genfromtxt("sensor_summary.csv", delimiter=",", skip_header=1)
print(f"Reload check — shape: {loaded.shape}, row 0: {loaded[0].round(2)}")
