"""Read the local 2022 grid and result tables for tests 053 and 055."""

import json

import pandas as pd

from ai.preprocessing.q1_preprocessing import ROOT


def historical_grids(folder=ROOT / "data/events/2022"):
    """Pair official grid and result rows by car number within each 2022 race."""
    meetings = (1124, 1125, 1108, 1109, 1110, 1111, 1112, 1126, 1113, 1114, 1115,
                1116, 1117, 1118, 1119, 1120, 1133, 1134, 1135, 1136, 1137, 1138)
    pit_starts = {1109: 24, 1115: 77, 1134: 10}
    rows = []
    for meeting in meetings:
        tables = []
        for kind in ("starting-grid", "race-result"):
            table = json.loads((folder / f"{meeting}_{kind}.json").read_text(encoding="utf-8"))
            if not table["url"].startswith(f"https://www.formula1.com/en/results/2022/races/{meeting}/"):
                raise ValueError(f"Unexpected source for {meeting}.")
            tables.append(table["rows"])
        grid, results = tables
        positions = {int(row[1]): int(row[0]) for row in grid}
        if len(positions) != len(grid) or sorted(positions.values()) != list(range(1, len(grid) + 1)):
            raise ValueError(f"Invalid grid for {meeting}.")
        if meeting in pit_starts:
            positions[pit_starts[meeting]] = len(grid) + 1
        by_car = {int(row[1]): row for row in results}
        if len(by_car) != len(results) or set(by_car) != set(positions) or len(by_car) != (19 if meeting == 1125 else 20):
            raise ValueError(f"Grid and results disagree for {meeting}.")
        if sorted(row[0] for row in results if row[0] in ("1", "2", "3")) != ["1", "2", "3"]:
            raise ValueError(f"Invalid podium for {meeting}.")
        for car, position in positions.items():
            result = by_car[car]
            if result[5] == "DNS":
                if (meeting, car) != (1125, 22):
                    raise ValueError("Unexpected non-starter.")
                continue
            if result[0] == "NC" and result[5] != "DNF":
                raise ValueError(f"Unknown status for {meeting}/{car}.")
            rows.append(dict(meeting_key=meeting, driver_id=car, grid_position=position,
                             podium=int(result[0] in ("1", "2", "3")), dnf=int(result[5] == "DNF")))
    records = pd.DataFrame(rows).set_index(["meeting_key", "driver_id"])
    if not records.index.is_unique or len(records) != 438 or records.dnf.sum() != 72:
        raise ValueError("Expected 438 starters and 72 retirements in 2022.")
    return records
