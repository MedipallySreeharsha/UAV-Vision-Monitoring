
import pandas as pd

# Load tracking report
file_path = "results/tracking_report_v2.csv"

df = pd.read_csv(file_path)

# Calculate vertical centre of each bounding box
df["Center_Y"] = (df["Y1"] + df["Y2"]) / 2

# Candidate counting-line positions
lines = [150, 250, 400, 600, 1500, 1800]

print("\n===== POTENTIAL COUNTING LINE ANALYSIS =====")

for line in lines:

    total_crossings = 0

    for (object_name, track_id), group in df.groupby(
        ["Object", "Track_ID"]
    ):

        group = group.sort_values("Frame")

        positions = group["Center_Y"].tolist()

        crossings = sum(
            (previous - line) * (current - line) < 0
            for previous, current in zip(
                positions,
                positions[1:]
            )
        )

        total_crossings += crossings

    print(
        f"Line Y={line}: "
        f"{total_crossings} observed crossings"
    )

print("\nAnalysis completed!")
