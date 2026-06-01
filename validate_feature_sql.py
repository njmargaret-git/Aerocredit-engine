import duckdb
from pathlib import Path
root = Path("C:/Users/User/OneDrive/Desktop/agritech model")
conn = duckdb.connect(":memory:")
conn.execute(f"CREATE VIEW fact_weather_daily AS SELECT * FROM read_csv_auto('{root / 'fact_weather_daily.csv'}')")
conn.execute(f"CREATE VIEW fact_loans AS SELECT * FROM read_csv_auto('{root / 'fact_loans.csv'}')")
conn.execute(f"CREATE VIEW dim_farmers AS SELECT * FROM read_csv_auto('{root / 'dim_farmers.csv'}')")
query = Path(root / 'feature.sql').read_text()
res = conn.execute(query).fetchdf()
output_path = root / 'feature_results.csv'
res.to_csv(output_path, index=False)
print('rows', len(res))
print(res.head(3).to_string(index=False))
print(f'Wrote result CSV to: {output_path}')
