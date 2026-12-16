# ML Soft Sensor for Corrosion-Induced Iron Pickup in a Urea Plant MP Decomposer

## Problem
Tube corrosion in the Medium Pressure Decomposer releases iron (Fe) into the urea solution.
This project predicts Fe (ppm) at the decomposer bottom (regression).

**Inputs:** urea load (%), bottom temperature (°C), passivation air (NMC/h), exposure days.

## Data
30 approximate values, read by eye from a plant failure-analysis trend graph (2021).

## Results (leave-one-out)
| Model | R² | RMSE (ppm) | MAE (ppm) |
|---|---|---|---|
| Linear regression (baseline) | 0.53 | 0.119 | 0.094 |
| Tuned random forest | 0.62 | 0.107 | 0.083 |

## Files
- `app.py`: Streamlit app
- `stage2_python_code.ipynb` / `mpd_stage2.py`: ML pipeline
- `mpd_data.csv`: dataset (keep it in the same folder as `app.py`)
- `requirements.txt`: libraries
- `graph*.png`: diagnostic and trend graphs

## Run
    pip install -r requirements.txt
    streamlit run app.py

## Limitations
Small, approximate dataset. Operating variables changed together, so results show association,
not cause. Tube Cr/Ni content is not a model input. Not for plant decisions.
