#!/usr/bin/env python3
"""crowns.json (measure-crowns.py, then sens.py) -> native/eo-props/data/crown-outlines-v1.json.

Keeps what the measurement holds up: sizes, the upper half of the outline, how uneven a crown is.
Leaves out the lower half of the outline, the widest level and the exponents under it (they change
with how empty azimuth sectors are counted) and the gap share as a side view (it is seen from above).
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', '..', '..', 'native', 'eo-props', 'data', 'crown-outlines-v1.json')
Q = ('q25', 'median', 'q75')


def quart(v):
    return [v[k] for k in Q]


def group(g):
    o = g['outline_true']
    up = [i for i, t in enumerate(o['t']) if t >= 0.5]
    return {
        'trees': g['trees'],
        'height_m': quart(g['height']),
        'width_over_height': quart(g['width_over_height']),
        'base_over_height': quart(g['base_over_height']),
        'upper_t': [o['t'][i] for i in up],
        'upper_radius_share': {k: [round(o[k][i], 3) for i in up] for k in Q},
        'sector_spread': quart(g['sector_spread']),
        'lobe_amplitude': quart(g['lobe_amplitude']),
        'gap_from_above': quart(g['gap']),
    }


def main():
    d = json.load(open(sys.argv[1]))
    out = {
        'about': 'Open-grown San Francisco street trees seen by the airborne laser survey of 2023-04-20. Three numbers are '
                 'the lower quartile, median and upper quartile over trees. Groups under 8 trees are left out. '
                 'base_over_height is about the lowest leaf and uncertain by 0.05. upper_radius_share is the radius over the '
                 "crown's greatest radius at upper_t (0 crown base, 1 top), the measuring program's own widening removed. "
                 'sector_spread is the spread of the radius round the trunk over its mean; lobe_amplitude the part of it from '
                 'lobes. gap_from_above is the share of pulses through the outline that meet no leaf or branch.',
        'not_measured': 'The lower half of the outline and the widest level; see-through from the side; Lophostemon, '
                        'Cupressus macrocarpa and Ginkgo (fewer than 8 trees each).',
        'source_and_licence': d['meta']['source_and_licence'],
        'kept_of_listed': [d['meta']['kept'], d['meta']['listed_trees_in_areas']],
        'species': {k: group(v) for k, v in sorted(d['species'].items()) if v['trees'] >= 8},
        'habits': {k: group(v) for k, v in sorted(d['habits'].items()) if v['trees'] >= 8},
    }
    text = json.dumps(out, indent=1, ensure_ascii=False)
    import re
    text = re.sub(r'\[\s+([-\d.,\s]+?)\s+\]', lambda m: '[' + re.sub(r'\s+', ' ', m[1]) + ']', text)
    open(OUT, 'w').write(text + '\n')


if __name__ == '__main__':
    main()
