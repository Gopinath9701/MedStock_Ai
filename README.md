# MedStock AI (prototype)
Run: `pip install -r requirements.txt && python medstock.py && python test_medstock.py`
Demo: open `output/dashboard.html` in a browser (no server needed).

- System A (forecasting): `evaluate`, `analyse` in medstock.py. Trained on data before 2026, tested on 2026.
- System B (decisions): shortage/excess rules, `redistribute`, procurement, expiry, budget.
- System C: hospital, district and state views.

## Method
- Weekly need = forecast x max(1, lead time in weeks) + minimum stock.
- Excess = stock above need plus one more week of forecast.
- Transfers prefer the same district, and donors closest to expiry (over 30 days).
- Error is WAPE: total absolute error / total demand.

## Limits (fix before real use)
- Source data is synthetic. Forecast error is high (see output/metrics.json).
- Pilot records are sparse and often months old.
- Unit prices and expiry dates are invented placeholders.
- No patient footfall column; disease counts are not used as forecast inputs.
- Shortage prediction is rule-based. No login or access control.
