"""Write LICENCES.md: author, page and licence of every item and of every source file it was made from.

usage: python3 -I licences.py FOLDER_WITH_THE_SETS > LICENCES.md
FOLDER holds items/, hard/, soft/, front/, floor/, floor2/ and things/<set>/, each with out/<item>/<item>.provenance.json.
"""
import collections
import glob
import json
import os
import sys


def link(page):
    return f'[page]({page})' if page.startswith('http') else page


def main(root):
    print('# Authors and licences\n\nWritten by `licences.py` from each item\'s provenance record.')
    count = collections.Counter()
    for part in ('items', 'hard', 'soft', 'front', 'floor', 'floor2', 'things/living', 'things/kitchen', 'things/soft'):
        records = [json.load(open(f)) | {'item': os.path.basename(f)[:-len('.provenance.json')]}
                   for f in sorted(glob.glob(os.path.join(root, part, 'out/*/*.provenance.json')))]
        print(f'\n## {part}: {len(records)} items\n\n| item | from | author | licence | source |\n|---|---|---|---|---|')
        used = {}
        for r in records:
            count[r['licence']] += 1
            print(f"| {r['item']} | {r['title']} | {r['author']} | {r['licence']} | {link(r['page'])} |")
            for s in r.get('sourceFiles', []):
                if s.get('author') and s.get('page', '').startswith('http'):
                    used[(s.get('page', ''), s['author'], s.get('licence', r['licence']))] = True
        if used:
            print('\nScanned surfaces and fonts used in this set:\n')
            for page, author, licence in sorted(used):
                print(f'- {page}: {author}, {licence}')
    print('\nLicences of the items: ' + ', '.join(f'{k} {n}' for k, n in sorted(count.items())))


main(sys.argv[1])
