from pathlib import Path
import json
import sys
# Share the exact timing source with the sandbox's film assembler.
modules = next((root/"pov/look/scripts/modules" for root in Path(__file__).resolve().parents
                if (root/"pov/look/scripts/modules/signal_clock.py").is_file()), None)
if modules is None:
    raise FileNotFoundError("The street sandbox lighting tools are missing")
sys.path.insert(0, str(modules))
import signal_clock

def write_schedule(folder):
    folder = Path(folder)
    props = json.loads((folder/"props.json").read_bytes())
    camera = json.loads((folder/"camera_path.json").read_bytes())
    schedule = signal_clock.schedule(folder, props, camera)
    if schedule:
        data = json.dumps(schedule, separators=(",",":")).encode()
        (folder/"signal_clock.json").write_bytes(data)
        print(folder, len(schedule["heads"]), len(data))

if __name__ == "__main__":
    for arg in sys.argv[1:]:
        write_schedule(arg)
