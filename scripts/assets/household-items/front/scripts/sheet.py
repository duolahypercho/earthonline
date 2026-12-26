"""python3 sheet.py : the close views on one sheet."""
import glob, os
from PIL import Image, ImageDraw
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'renders')
order = ['garage_door', 'garage_door_plain', 'garage_door_glazed', 'entry_gate', 'entry_gate_b', 'porch_light_b', 'house_number_plate', 'rail_level', 'rail_slope', 'rail_post', 'porch_light', 'downpipe', 'gas_meter', 'dryer_vent', 'vent_round', 'vent_square', 'hose_bib', 'coping_stucco', 'coping_metal']
files = [f for n in order for f in sorted(glob.glob(os.path.join(R, f'close_{n}_[0-9].png')))]
T, cols = 600, 5
sheet = Image.new('RGB', (cols * T, -(-len(files) // cols) * T), (30, 30, 30))
d = ImageDraw.Draw(sheet)
for i, f in enumerate(files):
    x, y = (i % cols) * T, (i // cols) * T
    sheet.paste(Image.open(f).convert('RGB').resize((T - 4, T - 4), Image.LANCZOS), (x + 2, y + 2))
    name = os.path.basename(f)[6:-6].replace('_', ' ')
    d.rectangle((x + 2, y + 2, x + 12 + 7 * len(name), y + 20), fill=(0, 0, 0))
    d.text((x + 7, y + 5), name, fill=(255, 255, 255))
sheet.save(os.path.join(R, 'sheet_close.jpg'), quality=92)
print(len(files), sheet.size)
