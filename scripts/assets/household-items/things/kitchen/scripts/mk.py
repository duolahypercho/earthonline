"""bl.sh mk.py <item> ...   (each item lives in it_<item>.py with a SPEC dict)"""
import importlib, os, sys, time
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import klib
for name in sys.argv[sys.argv.index('--') + 1:]:
    t = time.time()
    klib.lib._fonts.clear(); klib.lib._words.clear()     # the check reloads Blender, which drops loaded fonts
    mod = importlib.import_module('it_' + name)
    klib.export(name, module='it_' + name, **mod.SPEC)
    print(name, 'seconds', round(time.time() - t), flush=True)
