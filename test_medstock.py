import pandas as pd, medstock as m
as_of = pd.Timestamp("2026-12-21")
d = m.load("data/medstock.csv", as_of)
metrics, p = m.evaluate(d)
s = m.analyse(d, p, as_of)
moves, buy = m.redistribute(s)
assert d.date.max() <= as_of
assert set(s.district) == set(m.PILOT) and (s.next_week >= 0).all()
assert s.forecast_13_weeks.map(len).eq(13).all()
assert all(point["demand"] >= 0 for weeks in s.forecast_13_weeks for point in weeks)
assert sum(x["units"] for x in moves) + sum(x["units"] for x in buy) == s.shortage.sum()
for f, g in pd.DataFrame(moves, columns=["source", "medicine", "units"]).groupby(["source", "medicine"]):
    assert g.units.sum() <= s[(s.facility_id == f[0]) & (s.medicine_name == f[1])].excess.sum()
print("All tests passed", metrics)
