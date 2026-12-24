import re
s = open('bed.py').read()
def sub(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)
sub("import cloth, drape, softsim\n", "import cloth, drape, softsim\nsys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'c1'))\nimport blanket as wool_blanket\n")
sub("def thicken(mid, nx, ny, step_x, step_y, t_of, top_atlas, bot_atlas, kind, under):", "def thicken(mid, nx, ny, step_x, step_y, t_of, top_atlas, bot_atlas, kind, under, rounded=False):")
sub("""    V = []; EF = []; EC = []; run = 0.0; ech = []
    for i, j in loop: V.append(top[j * nx + i]); V.append(bot[j * nx + i])
    for k in range(len(loop)):
        a, b = k, (k + 1) % len(loop); L = float(np.linalg.norm(V[2 * b] - V[2 * a]))
        L = max(L, 0.002)
        seg = int(run // 0.9); u0 = run - seg * 0.9; ech.append(seg + 1)
        q = [2 * a, 2 * a + 1, 2 * b + 1, 2 * b]; c = [(u0, 0.035), (u0, 0.0), (u0 + L, 0.0), (u0 + L, 0.035)]; run += L
        if sign < 0: q = q[::-1]; c = c[::-1]
        EF.append(q); EC.append(c)
""", """    V = []; EF = []; EC = []; run = 0.0; ech = []
    n_ring = 3 if rounded else 2                 # a rounded edge has a middle ring standing half a thickness out
    for i, j in loop:
        V.append(top[j * nx + i])
        if rounded:
            out_ = P[j, i] - P[min(max(j, 1), ny - 2), min(max(i, 1), nx - 2)]
            out_ /= max(np.linalg.norm(out_), 1e-9)
            m_ = P[j, i] + out_ * T[j, i] * 0.55
            m_[1] = np.clip(m_[1], -YLIM, HEAD_Y - 0.002); m_[2] = max(m_[2], 0.001)
            V.append(m_)
        V.append(bot[j * nx + i])
    dv = 0.035 / (n_ring - 1)
    for k in range(len(loop)):
        a, b = k, (k + 1) % len(loop); L = float(np.linalg.norm(V[n_ring * b] - V[n_ring * a]))
        L = max(L, 0.002)
        seg = int(run // 0.9); u0 = run - seg * 0.9; run += L
        for r_ in range(n_ring - 1):
            q = [n_ring * a + r_, n_ring * a + r_ + 1, n_ring * b + r_ + 1, n_ring * b + r_]
            c = [(u0, 0.035 - r_ * dv), (u0, 0.035 - (r_ + 1) * dv), (u0 + L, 0.035 - (r_ + 1) * dv), (u0 + L, 0.035 - r_ * dv)]
            if sign < 0: q = q[::-1]; c = c[::-1]
            EF.append(q); EC.append(c); ech.append(seg + 1)
""")
a = s.index("def widen(h, r):"); b = s.index("bpy.ops.wm.read_factory_settings(use_empty=True)\nsheet()")
s = s[:a] + '''def blanket():
    h, _ = cover_heights()
    V = []; F = []
    for Vp, Fp, C, ch, atlas, kind in parts:
        if kind in ('quilt', 'quilt_under', 'quilt_edge', 'sheet', 'pillow'):
            base = len(V); V += [tuple(p) for p in Vp.tolist()]; F += [[base + i for i in f] for f in Fp]
    out, nx, ny, sx, sy = wool_blanket.settle((V, F), (h, GX0, GY0, CELL))
    thicken(out, nx, ny, sx, sy, wool_blanket.thickness, 0, 0, 'blanket', 'blanket', rounded=True)

''' + s[b:]
# pattern coordinates, for the binding and stripes
sub("allV = []; faces = []; uvs = []; mat = []; kind_ = []; local = []", "allV = []; faces = []; uvs = []; pats = []; mat = []; kind_ = []; local = []")
sub("faces.append([base + i for i in q]); uvs.extend(offsets[(pi, f)]);", "faces.append([base + i for i in q]); uvs.extend(offsets[(pi, f)]); pats.extend(C[f]);")
sub("me.uv_layers.new(name='UVMap').data.foreach_set('uv', np.array(uvs, np.float32).ravel())", "me.uv_layers.new(name='UVMap').data.foreach_set('uv', np.array(uvs, np.float32).ravel())\nme.uv_layers.new(name='pat').data.foreach_set('uv', np.array(pats, np.float32).ravel())")
sub("MI = np.empty(nf, np.int32); me.polygons.foreach_get('material_index', MI)", "MI = np.empty(nf, np.int32); me.polygons.foreach_get('material_index', MI)\nPAT = np.empty(nf * 6, np.float32); me.uv_layers['pat'].data.foreach_get('uv', PAT); PAT = PAT.reshape(nf, 3, 2)")
a = s.index("    bl = is_('blanket', 'blanket_edge')"); b = s.index("    wd_ = is_('wood')")
s = s[:a] + '''    bl = is_('blanket', 'blanket_edge')
    if bl.any():
        wool_c = np.array([0.145, 0.095, 0.058], np.float32)
        alb[bl] = wool_c * weave(wool, bl, 1.0)
        alb[bl] *= (1 + (noise(pos[bl], 0.12, 7) - 0.5) * 0.22)[:, None]
        pill = sm(noise(Q[bl], 0.005, 8), 0.74, 0.86)                     # light pilling
        alb[bl] *= (1 + 0.14 * pill)[:, None]
        pt = (PAT[f] * b[..., None]).sum(1)                                # metres on the blanket's own pattern
        ps, pv = pt[:, 0], pt[:, 1]
        body = is_('blanket')
        edge_d = np.minimum(np.minimum(ps, wool_blanket.W_ - ps), np.minimum(pv, wool_blanket.L_ - pv))
        for d0, hw in ((0.135, 0.020), (0.185, 0.005)):                    # two woven stripes near one end
            st = body & (np.abs(wool_blanket.L_ - pv - d0) < hw)
            alb[st] = np.array((0.32, 0.26, 0.17), np.float32) * np.clip(alb[st] @ LUMA / 0.11, 0.75, 1.25)[:, None]
        bind = is_('blanket_edge') | (body & (edge_d < wool_blanket.BIND_W))
        if bind.any():                                                     # satin binding, stitched on
            det[bind] = (0, 0, 1)
            alb[bind] = wool_c * 0.82 * weave(linen, bind, 0.25)
            det[bind] *= (0.35, 0.35, 1)
            rough[bind] = 0.55 + (n1[bind] - 0.5) * 0.12
            run_ = np.where(np.minimum(ps, wool_blanket.W_ - ps) < np.minimum(pv, wool_blanket.L_ - pv), pv, ps)
            row = body & (np.abs(edge_d - (wool_blanket.BIND_W - 0.004)) < 0.0013)
            alb[row & ((run_ % 0.006) < 0.0042)] *= 1.45                   # stitches
            lip = body & (np.abs(edge_d - wool_blanket.BIND_W) < 0.0016)   # the step down off the binding
            alb[lip] *= 0.80
            occ[lip] = 0.85
''' + s[b:]
sub("bpy.ops.wm.save_as_mainfile(filepath=BL + '/bed.blend', compress=True)", "me.uv_layers.remove(me.uv_layers['pat']); me.uv_layers.active_index = 0\nbpy.ops.wm.save_as_mainfile(filepath=BL + '/bed.blend', compress=True)")
open('bed.py', 'w').write(s)
s = open('items_cfg.py').read()
sub("    scripts=['bed.py', 'drape.py', 'cloth.py', 'tex.py', 'export.py', 'glbw.py', 'items_cfg.py'],", "    scripts=['bed.py', 'c1/blanket.py', 'drape.py', 'softsim.py', 'cloth.py', 'tex.py', 'export.py', 'glbw.py', 'items_cfg.py'],")
sub("'two unequal pillows, one with a head dent', 'scanned CC0 cloth and wood at true size'])", "'two unequal pillows, one with a head dent', 'scanned CC0 cloth and wood at true size',\n             '1.52 x 1.27 m wool blanket, 6 mm, with a stitched binding, thrown back over the foot corner'])")
open('items_cfg.py', 'w').write(s)
