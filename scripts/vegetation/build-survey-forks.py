#!/usr/bin/env python3
"""The height at which each `--tree-forms` shape was asked to fork, as a share of its height.

    python3 scripts/vegetation/build-survey-forks.py

build-survey-forms.py draws that share from the species' habit (street photographs, see
survey-forms-v1.habits.json), but the grower lets the lowest heavy limb leave as low as 0.8 of
it, and that limb is where a stem is seen to part. The game lifts the fork back to the share
asked for (survey_models/forms.rs `lift_fork`). The share is drawn again here from the same
seeds, so the shapes need not be grown again. Writes data/survey-forms-v1.forks.json: `fork`
holds [species-table row, shape, share in thousandths], without the shapes that keep one leader.
Needs numpy.
"""
import gzip
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location('build_survey_forms', HERE / 'build-survey-forms.py')
forms = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(forms)
OUT = forms.OUT.with_name('survey-forms-v1.forks.json')


def main():
    table = json.loads(forms.HABITS.read_text())
    rows = json.loads(forms.models.TABLE.read_text())['rows']
    out = []
    for record in json.loads(gzip.decompress(forms.OUT.read_bytes())):
        row, shape = record['tree']['row'], record['shape']
        height, width, _, dbh = record['size']
        form = dict(shape=shape, height=height / 100, width=width / 100, dbh=dbh / 10, regime='')
        fork = forms.shape_input(rows[row]['key'], form, forms.habit_of(table, rows[row]))['fork']
        if fork is not None:
            out.append([row, shape, round(fork * 1000)])
    OUT.write_text(json.dumps(dict(forms=forms.digest(forms.OUT), fork=out), separators=(',', ':')) + '\n')
    print(len(out), 'forks,', OUT)


if __name__ == '__main__':
    main()
