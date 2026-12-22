"""MedStock AI: data -> SQLite -> forecast -> risk/redistribution/expiry/budget -> dashboard.
Run: python medstock.py [--as-of YYYY-MM-DD]"""
import argparse, json, sqlite3, zlib
import numpy as np, pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OrdinalEncoder

PILOT = ["Ananthapuramu", "Sri Sathya Sai"]
CAT = ["medicine_id", "facility_type", "district", "rural_urban"]
NUM = ["week_sin", "week_cos", "trend", "hist_facility", "hist_medicine"]
KEY = ["facility_id", "medicine_id"]

def load(path, as_of):
    d = pd.read_csv(path, parse_dates=["date"])
    assert not d.duplicated(["date"] + KEY).any(), "duplicate rows"
    assert (d[["opening_stock", "medicine_demand", "closing_stock"]] >= 0).all().all(), "negative values"
    return d[d.date <= as_of].sort_values("date").reset_index(drop=True)

def features(d, history):
    """Only information known before the week being forecast."""
    d = d.copy()
    w = d.date.dt.isocalendar().week.astype(float)
    d["week_sin"], d["week_cos"] = np.sin(w * 2*np.pi/52), np.cos(w * 2*np.pi/52)
    d["trend"] = (d.date - pd.Timestamp("2022-01-01")).dt.days
    for name, keys in (("hist_facility", ["facility_type", "medicine_id"]), ("hist_medicine", ["medicine_id"])):
        d[name] = d.set_index(keys).index.map(history.groupby(keys).medicine_demand.mean())
    return d

def past_features(d):
    d = features(d, d)
    for name, keys in (("hist_facility", KEY), ("hist_medicine", ["medicine_id"])):
        d[name] = d.groupby(keys).medicine_demand.transform(lambda s: s.shift().expanding().mean())
    return d

def fit(train):
    enc = make_column_transformer((OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT),
                                  ("passthrough", NUM))
    x = enc.fit_transform(train)
    m = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.04, max_iter=200, random_state=1)
    m.fit(x, train.medicine_demand)
    return lambda f: np.clip(m.predict(enc.transform(f)), 0, None)

def evaluate(d):
    p = past_features(d)
    tr, te = p[p.date.dt.year < 2026], p[p.date.dt.year == 2026]
    pred = fit(tr)(te)
    base = te.hist_facility.fillna(te.hist_medicine)
    err = lambda y: round(float(np.abs(te.medicine_demand - y).sum() / te.medicine_demand.sum() * 100), 1)
    return {"test_rows": len(te), "model_wape_pct": err(pred), "baseline_wape_pct": err(base)}, p

def assumed(key, lo, hi):
    return lo + zlib.crc32(key.encode()) % (hi - lo + 1)

def analyse(d, p, as_of):
    predict = fit(p)
    s = d[d.district.isin(PILOT)].groupby(KEY).tail(1).copy()
    weeks = []
    for i in range(1, 14):
        f = s.assign(date=as_of + pd.Timedelta(weeks=i))
        f = features(f, d)
        f["hist_facility"] = f.set_index(KEY).index.map(d.groupby(KEY).medicine_demand.mean())
        weeks.append(predict(f))
    forecast_dates = [as_of + pd.Timedelta(weeks=i) for i in range(1, 14)]
    s["forecast_13_weeks"] = [
        [
            {"date": date.strftime("%Y-%m-%d"), "demand": round(float(weeks[week][row]), 1)}
            for week, date in enumerate(forecast_dates)
        ]
        for row in range(len(s))
    ]
    s["next_week"] = np.round(weeks[0], 1)
    s["quarter_demand"] = np.round(np.sum(weeks, axis=0))
    s["age_days"] = (as_of - s.date).dt.days
    s["stock"] = s.closing_stock
    s["need"] = np.ceil(s.next_week * np.maximum(1, s.lead_time_days/7) + s.minimum_stock)
    s["shortage"] = np.maximum(0, s.need - s.stock).astype(int)
    s["excess"] = np.maximum(0, np.floor(s.stock - s.need - s.next_week)).astype(int)
    s["status"] = np.select([s.shortage > 0, s.excess > 0], ["Shortage", "Excess"], "OK")
    # ASSUMED values: the source data has no prices or batch expiry dates
    s["unit_price"] = s.medicine_id.map(lambda m: assumed(m, 2, 60))
    s["days_to_expiry"] = [assumed(a + b, 20, 540) for a, b in zip(s.facility_id, s.medicine_id)]
    usable = s.next_week / 7 * s.days_to_expiry
    s["expiry_risk_units"] = np.maximum(0, np.floor(s.stock - usable)).astype(int)
    s["quarter_budget"] = np.maximum(0, s.quarter_demand + s.minimum_stock - s.stock) * s.unit_price
    return s

def redistribute(s):
    moves, left, spare = [], s.shortage.to_dict(), s.excess.to_dict()
    for i in s.sort_values("shortage", ascending=False).index:
        r = s.loc[i]
        donors = s[(s.medicine_id == r.medicine_id) & (s.excess > 0) & (s.days_to_expiry > 30)]
        donors = donors.assign(far=donors.district != r.district).sort_values(["far", "days_to_expiry"])
        for j, x in donors.iterrows():
            q = min(left[i], spare[j])
            if q > 0:
                left[i] -= q; spare[j] -= q
                moves.append(dict(medicine=r.medicine_name, source=x.facility_id, destination=r.facility_id,
                                  from_district=x.district, district=r.district, units=int(q),
                                  oldest_record_days=int(max(r.age_days, x.age_days))))
    buy = s.assign(units=pd.Series(left)).query("units > 0")
    buy = buy.assign(cost=buy.units * buy.unit_price)
    return moves, buy[["district", "facility_id", "medicine_name", "units", "cost"]].to_dict("records")

def main():
    a = argparse.ArgumentParser()
    a.add_argument("--as-of", default="2026-12-21")
    as_of = pd.Timestamp(a.parse_args().as_of)
    d = load("data/medstock.csv", as_of)
    metrics, p = evaluate(d)
    s = analyse(d, p, as_of)
    moves, buy = redistribute(s)
    cols = ["district", "facility_id", "facility_type", "medicine_id", "medicine_name", "medicine_category",
            "date", "age_days", "stock", "next_week", "need", "shortage", "excess", "status",
            "days_to_expiry", "expiry_risk_units", "quarter_demand", "quarter_budget"]
    stock = s[cols].assign(date=s.date.dt.strftime("%Y-%m-%d"))
    # statewide view: recorded demand and unmet demand, last 52 weeks
    recent = d[d.date > as_of - pd.Timedelta(weeks=52)]
    state = recent.groupby("district")[["medicine_demand", "unmet_demand", "stockout"]].sum()
    state["unmet_pct"] = (state.unmet_demand / state.medicine_demand * 100).round(1)
    state = state.sort_values("unmet_pct", ascending=False).reset_index()
    season = d[d.district.isin(PILOT)].groupby(["district", "season"]).medicine_demand.mean().round(1).reset_index()
    history = d[d.district.isin(PILOT)][
        ["date", "district", "facility_id", "medicine_id", "medicine_name", "medicine_demand"]
    ].copy()
    history["date"] = history.date.dt.strftime("%Y-%m-%d")
    forecast = [
        {
            "district": row["district"],
            "facility_id": row["facility_id"],
            "medicine_id": row["medicine_id"],
            "medicine_name": row["medicine_name"],
            **point,
        }
        for row in s[["district", "facility_id", "medicine_id", "medicine_name", "forecast_13_weeks"]].to_dict("records")
        for point in row["forecast_13_weeks"]
    ]
    monthly = d.assign(month=d.date.dt.to_period("M").astype(str)).groupby(
        ["month", "district", "facility_id"], as_index=False
    ).medicine_consumption.sum().rename(columns={"medicine_consumption": "consumption"})
    monthly = monthly.to_dict("records")
    transactions = d[
        ["date", "district", "facility_id", "medicine_name", "opening_stock", "medicine_demand",
         "closing_stock", "stockout", "unmet_demand"]
    ].copy()
    transactions["date"] = transactions.date.dt.strftime("%Y-%m-%d")

    with sqlite3.connect("output/medstock.db") as db:
        for name, t in (("records", d), ("pilot_stock", stock), ("transfers", pd.DataFrame(moves)),
                        ("procurement", pd.DataFrame(buy)), ("district_risk", state)):
            t.to_sql(name, db, if_exists="replace", index=False)
    stock.to_csv("output/pilot_stock.csv", index=False)
    pd.DataFrame(moves).to_csv("output/transfers.csv", index=False)
    pd.DataFrame(buy).to_csv("output/procurement.csv", index=False)
    json.dump(metrics, open("output/metrics.json", "w"), indent=2)
    data = dict(asof=str(as_of.date()), metrics=metrics, stock=stock.to_dict("records"), moves=moves, buy=buy,
                state=state.to_dict("records"), season=season.to_dict("records"),
                history=history.to_dict("records"), forecast=forecast, monthly=monthly,
                transactions=transactions.to_dict("records"))
    html = open("template.html").read().replace("__DATA__", json.dumps(data, default=int).replace("</", "<\\/"))
    open("output/dashboard.html", "w").write(html)
    print(metrics, "| series", len(s), "| transfers", len(moves), "| buy lines", len(buy),
          "| median record age", s.age_days.median())

if __name__ == "__main__":
    main()
