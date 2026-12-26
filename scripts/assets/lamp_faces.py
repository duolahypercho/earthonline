"""The glowing faces of a lamp's GLB in true luminance, for the engine (eo-render authored.rs `F_TRUE_NITS`):
the material `lamp` becomes `lamp:nits`, its emissive strength in cd/m2, and every other material gives
off no light (a library lamp's glow map covers its housing too, and the engine reads no glow map).

  python3 lamp_faces.py in.glb out.glb nits
"""
import json
import struct
import sys


def set_faces(data, nits):
    n = struct.unpack('<I', data[12:16])[0]
    g = json.loads(data[20:20 + n])
    for m in g['materials']:
        ext = m.get('extensions', {})
        if m['name'].split(':')[0] == 'lamp':
            m['name'] = 'lamp:nits'
            m.setdefault('extensions', {})['KHR_materials_emissive_strength'] = {'emissiveStrength': nits}
        else:
            for k in ('emissiveFactor', 'emissiveTexture'):
                m.pop(k, None)
            ext.pop('KHR_materials_emissive_strength', None)
            if 'extensions' in m and not ext:
                m.pop('extensions')
    text = json.dumps(g, separators=(',', ':')).encode()
    text += b' ' * (-len(text) % 4)
    rest = data[20 + n:]
    return struct.pack('<4sIIII', b'glTF', 2, 20 + len(text) + len(rest), len(text), 0x4E4F534A) + text + rest


if __name__ == '__main__':
    open(sys.argv[2], 'wb').write(set_faces(open(sys.argv[1], 'rb').read(), float(sys.argv[3])))
