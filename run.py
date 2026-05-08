import argparse       
import json            
import logging        
import sys             
import time            

import numpy as np     
import pandas as pd    
import yaml            



def parse_args():
    parser = argparse.ArgumentParser(description="MLOps batch signal pipeline")
    parser.add_argument("--input",    required=True,  help="Path to input CSV file")
    parser.add_argument("--config",   required=True,  help="Path to YAML config file")
    parser.add_argument("--output",   required=True,  help="Path to write metrics JSON")
    parser.add_argument("--log-file", required=True,  help="Path to write log file")
    return parser.parse_args()




def setup_logging(log_file: str):
    log_format = "%(asctime)s | %(levelname)s | %(message)s"
    date_format = "%Y-%m-%d %H:%M:%S"

   
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)   

    
    fh = logging.FileHandler(log_file, mode="w")   
    fh.setFormatter(logging.Formatter(log_format, datefmt=date_format))
    logger.addHandler(fh)

    
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter(log_format, datefmt=date_format))
    logger.addHandler(sh)

    return logger




def write_metrics(output_path: str, payload: dict):
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)   




def load_config(config_path: str) -> dict:
    logging.info(f"Loading config from: {config_path}")
    try:
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)   
    except FileNotFoundError:
        raise ValueError(f"Config file not found: {config_path}")
    except yaml.YAMLError as e:
        raise ValueError(f"Invalid YAML format: {e}")

   
    required_keys = ["seed", "window", "version"]
    for key in required_keys:
        if key not in cfg:
            raise ValueError(f"Missing required config field: '{key}'")

    if not isinstance(cfg["seed"], int):
        raise ValueError(f"'seed' must be an integer, got: {type(cfg['seed'])}")
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise ValueError(f"'window' must be a positive integer, got: {cfg['window']}")

    logging.info(f"Config loaded — seed={cfg['seed']}, window={cfg['window']}, version={cfg['version']}")
    return cfg




def load_data(input_path: str) -> pd.DataFrame:
    logging.info(f"Loading dataset from: {input_path}")
    try:
       
        with open(input_path, "r") as f:
            lines = [line.strip().strip('"') for line in f if line.strip()]
        from io import StringIO
        df = pd.read_csv(StringIO("\n".join(lines)))
    except FileNotFoundError:
        raise ValueError(f"Input file not found: {input_path}")
    except Exception as e:
        raise ValueError(f"Failed to parse CSV: {e}")

   
    if df.empty:
        raise ValueError("Input CSV is empty.")

    
    df.columns = [c.lower().strip() for c in df.columns]
    if "close" not in df.columns:
        raise ValueError("Required column 'close' not found in CSV.")

   
    if df["close"].isna().all():
        raise ValueError("Column 'close' contains only NaN values.")

    logging.info(f"Dataset loaded — {len(df)} rows, columns: {list(df.columns)}")
    return df




def compute_signal(df: pd.DataFrame, window: int) -> pd.DataFrame:
    logging.info(f"Computing rolling mean with window={window}")

    
    df["rolling_mean"] = df["close"].rolling(window=window).mean()

    logging.info("Rolling mean computed. Generating binary signal...")

   
    df["signal"] = np.nan  

    valid_mask = df["rolling_mean"].notna()  
    df.loc[valid_mask, "signal"] = (
        df.loc[valid_mask, "close"] > df.loc[valid_mask, "rolling_mean"]
    ).astype(int)   

    signal_rows = valid_mask.sum()
    logging.info(f"Signal generated for {signal_rows} rows (excluded first {window - 1} NaN rows)")
    return df




def main():
    args = parse_args()

   
    setup_logging(args.log_file)
    logging.info("=" * 50)
    logging.info("Job started")
    logging.info("=" * 50)

    
    start_time = time.time()

    
    try:
       
        cfg = load_config(args.config)

       
        np.random.seed(cfg["seed"])
        logging.info(f"Random seed set: {cfg['seed']}")

        
        df = load_data(args.input)

        
        df = compute_signal(df, cfg["window"])

        
        valid_signals = df["signal"].dropna()
        rows_processed = len(valid_signals)
        signal_rate = round(float(valid_signals.mean()), 4)  

        
        latency_ms = int((time.time() - start_time) * 1000)

        logging.info(f"Metrics — rows_processed={rows_processed}, signal_rate={signal_rate}, latency_ms={latency_ms}ms")

       
        metrics = {
            "version": cfg["version"],
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": signal_rate,
            "latency_ms": latency_ms,
            "seed": cfg["seed"],
            "status": "success"
        }
        write_metrics(args.output, metrics)

       
        print(json.dumps(metrics, indent=2))

        logging.info("=" * 50)
        logging.info(f"Job completed successfully. Metrics written to: {args.output}")
        logging.info("=" * 50)

        sys.exit(0)   

    except Exception as e:
       
        logging.error(f"Job failed: {e}", exc_info=True)   
        error_payload = {
            "version": "v1",   
            "status": "error",
            "error_message": str(e)
        }
       
        try:
            write_metrics(args.output, error_payload)
            logging.info(f"Error metrics written to: {args.output}")
        except Exception as write_err:
            logging.error(f"Could not write error metrics: {write_err}")

        print(json.dumps(error_payload, indent=2))  
        sys.exit(1)   


if __name__ == "__main__":
    main()