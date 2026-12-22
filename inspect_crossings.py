
import pandas as pd

df = pd.read_csv("results/tracking_report_v2.csv")

df["Center_Y"] = (df["Y1"] + df["Y2"]) / 2

line = 250

print("\n===== CROSSING DETAILS: Y=250 =====")

for (obj, tid), group in df.groupby(["Object", "Track_ID"]):

    group = group.sort_values("Frame")

    rows = group[["Frame", "Center_Y"]].values.tolist()

    for previous, current in zip(rows, rows[1:]):

        frame1, y1 = previous
        frame2, y2 = current

        if (y1 - line) * (y2 - line) < 0:

            direction = (
                "TOP TO BOTTOM"
                if y1 < line
                else "BOTTOM TO TOP"
            )

            print(
                f"Object: {obj} | "
                f"ID: {tid} | "
                f"Frames: {int(frame1)}-{int(frame2)} | "
                f"Direction: {direction} | "
                f"Y: {y1:.1f} -> {y2:.1f}"
            )

print("\nInspection completed!")
