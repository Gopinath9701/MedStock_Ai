# Blueprint
Users: hospital pharmacist (stock, shortages), district officer (transfers, procurement), state officials (district risk).
Flow: CSV -> checks -> SQLite -> forecast -> risk -> transfers/procurement/expiry/budget -> dashboards.
Scope: pilot in Anantapur and Sri Sathya Sai; statewide ranking covers every district in the data
(28 names, including Polavaram and Markapuram, not the 26 in the original plan).

| Phase | Status |
|---|---|
| 1-4 Requirements, data, database, analytics | Prototype done |
| 5-7 Forecasting, risk, optimisation | Prototype done |
| 8 Expiry and budget | Done on assumed values |
| 9-10 Dashboards, testing | Basic |
| 11 Deployment | Offline HTML demo only |
| 12 Government outreach | Draft in pilot_proposal.md |
