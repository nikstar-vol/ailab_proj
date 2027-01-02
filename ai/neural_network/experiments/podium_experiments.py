"""Run 001–004 by default or select a numbered study with a command-line option."""

import argparse
import sys
from pathlib import Path

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ai.studies import phase1, phase2, phase3

STUDIES = (
    ("--compact", phase1.report_compact, "Test small feature groups against the grid."),
    ("--teammates", phase1.report_teammates, "Predict which teammate finishes ahead."),
    ("--resolution", phase2.report_resolution, "Compare Q1 lap resolutions in tests 016–020."),
    ("--matched", phase2.report_matched, "Compare Q1 resolutions at similar parameter counts in tests 021–025."),
    ("--projection", phase2.report_projection, "Compare PCA and random projections in tests 026–030."),
    ("--representation", phase2.report_representation, "Study capacity and representations in tests 031–035."),
    ("--large", phase2.report_large, "Run test 036 (618 inputs, 256/160 hidden units) with live losses and terminal charts."),
    ("--driver-features", phase3.report_driver_features, "Compare driver features in tests 037–041."),
    ("--race-models", phase3.report_race_models, "Compare race architectures in tests 042–046."),
    ("--race-losses", phase3.report_race_losses, "Compare 043 with objectives 047–050."),
    ("--race-history", phase3.report_race_history, "Run the training history study 051."),
    ("--expanded-history", phase3.report_expanded_history, "Run test 052 on the 70-race snapshot."),
    ("--pretraining", phase3.report_pretraining, "Compare historical grid pretraining in 053–055."),
    ("--race-final", phase3.report_race_final, "Compare frozen 048 with 026 and the grid."),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    for flag, run, description in STUDIES:
        mode.add_argument(flag, dest="run", action="store_const", const=run, help=description)
    parser.set_defaults(run=phase1.report_binary)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.run()


if __name__ == "__main__":
    main()
