"""Creates small CSV files for hand-testing ModelDoctor in Swagger UI."""
import csv
from pathlib import Path

out = Path("swagger_samples")
out.mkdir(exist_ok=True)


def write_csv(name, header, rows):
    with open(out / name, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


# 1. Every dataset issue at once (420 rows, 7 columns) + an imbalanced target
rows = []
for i in range(400):
    income = 30000.0 + ((i * 37) % 40) * 1000
    if i in (50, 150, 250):
        income = 800000.0          # outliers
    elif i % 13 == 5:
        income = ""                # missing values
    rows.append([
        f"C-{i:05d}", 20 + (i * 7) % 45, income, "India",
        "gold" if i % 50 == 0 else "basic", f"B{i % 70:02d}", 1 if i % 12 == 0 else 0,
    ])
rows += rows[:20]                  # 20 duplicated rows
write_csv("01_problem_dataset.csv",
          ["customer_id", "age", "income", "country", "tier", "branch", "churn"], rows)

# 2. A clean dataset (no findings expected)
write_csv("02_clean_dataset.csv", ["age", "city", "score", "churn"],
          [[20 + (i * 7) % 45, ["Kanpur", "Delhi", "Mumbai"][i % 3], float(i), i % 2] for i in range(60)])

# 3. Latin-1 encoded file (must be rejected on upload)
text = "name,city\n" + "\n".join(f"caf\u00e9{i},Z\u00fcrich" for i in range(30)) + "\n"
(out / "03_latin1_encoded.csv").write_bytes(text.encode("latin-1"))

# 4. Duplicate column names (uploads fine, cannot be validated/diagnosed)
(out / "04_duplicate_headers.csv").write_text("age,income,income\n21,25000,25000\n30,40000,40000\n", encoding="utf-8")

# 5. Header only, zero rows
(out / "05_header_only.csv").write_text("age,income,city\n", encoding="utf-8")

# 6. Single-class target
write_csv("06_single_class_target.csv", ["x", "churn"], [[float(i), 0] for i in range(60)])

# 7. Regression target
write_csv("07_regression_target.csv", ["x", "price"], [[float(i), round(1.5 + 0.37 * i, 2)] for i in range(60)])

# 8/9. Files that must be rejected before parsing
(out / "08_notes.txt").write_text("not a csv\n", encoding="utf-8")
(out / "09_empty.csv").write_bytes(b"")

print("Created:", *sorted(p.name for p in out.iterdir()), sep="\n  ")