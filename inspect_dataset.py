
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data")
REPORT = Path("dataset_report.txt")

with open(REPORT, "w", encoding="utf-8") as report:

    for file in DATA_DIR.glob("*.csv"):
        report.write("\n" + "=" * 60 + "\n")
        report.write(f"FILE: {file.name}\n")
        report.write("=" * 60 + "\n")

        try:
            df = pd.read_csv(file, nrows=5, encoding="utf-8")

            report.write(f"Columns: {df.columns.tolist()}\n")
            report.write("\nFirst 2 records:\n")
            report.write(df.head(2).to_string(index=False))
            report.write("\n")

            report.write("\nFile size: ")
            report.write(f"{file.stat().st_size / (1024**2):.2f} MB\n")

        except Exception as error:
            report.write(f"Error: {error}\n")

print("Inspection completed!")
print("Open dataset_report.txt to see the results.")
