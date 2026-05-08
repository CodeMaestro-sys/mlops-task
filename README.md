# MLOps Batch Signal Pipeline

A minimal MLOps-style batch job that computes a rolling-mean-based binary trading signal from OHLCV data.

---

## Project Structure

```
mlops-task/
├── run.py           # Main pipeline script
├── config.yaml      # Configuration (seed, window, version)
├── data.csv         # Input OHLCV dataset
├── requirements.txt # Python dependencies
├── Dockerfile       # Container definition
├── metrics.json     # Sample output (generated)
└── run.log          # Sample log (generated)
```

---

## Local Run Instructions

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the pipeline
```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

### 3. View outputs
```bash
cat metrics.json
cat run.log
```

---

## Docker Build & Run

### Build the image
```bash
docker build -t mlops-task .
```

### Run the container
```bash
docker run --rm mlops-task
```

> `--rm` removes the container after it exits (keeps things clean).

---

## Configuration (`config.yaml`)

| Field     | Type   | Description                        |
|-----------|--------|------------------------------------|
| `seed`    | int    | Random seed for reproducibility    |
| `window`  | int    | Rolling mean window size           |
| `version` | string | Pipeline version label             |

---

## Example `metrics.json` (Success)

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.4990,
  "latency_ms": 127,
  "seed": 42,
  "status": "success"
}
```

> `rows_processed` is 9996 (not 10000) because the first `window-1 = 4` rows have no rolling mean yet and are excluded from signal computation.

## Example `metrics.json` (Error)

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Required column 'close' not found in CSV."
}
```

---

## Signal Logic

- Compute `rolling_mean` of `close` over `window` rows
- `signal = 1` if `close > rolling_mean`, else `signal = 0`
- First `window - 1` rows are excluded (NaN rolling mean)
- `signal_rate = mean(signal)` over valid rows only