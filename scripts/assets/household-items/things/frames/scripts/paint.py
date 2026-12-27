# paint and wear of one frame (read into frames.py; same coats as the doors)
def painter(it):
    W, door, seed = it['W'], it['door'], it['seed']
    tone0 = np.float32(it['tone'])
    hw = W / 2 - PROUD
    xi = W / 2 + REVEAL
    xo = xi + CW
    zi = H + REVEAL
    bows, knocks = layout(it)

    def paint(c):
        x, d, z = c.P[..., 0], -c.P[..., 1], c.P[..., 2]      # d = into the doorway from the front face
        nm = c.name.split('.')[0]
        kind = c.mat.split('|')[0]
        board = nm
        part = nm[-1] if nm[-2:-1] == '_' else 'R'
        casing = nm.startswith('cas')
        front = nm.startswith('casF') or (not casing)
        head = part == 'H'
        sidex = -1.0 if part == 'L' else 1.0
        fs = seed + sum(ord(ch) * (i + 3) for i, ch in enumerate(nm)) * 7

        if kind == 'brass':
            c.alb *= (1 + (c.noise(0.010, seed + 60, 3) - 0.5) * 0.4)[..., None].astype(np.float32)
            c.mix(sstep(0.38, 0.70, c.noise(0.022, seed + 61, 3)) * 0.8, L(0.085, 0.052, 0.022), rough=0.55, metal=0.85)
            c.mix(sstep(0.62, 0.76, c.noise(0.005, seed + 62, 2)) * 0.5, L(0.045, 0.040, 0.022), rough=0.66, metal=0.6)
            # the bolt has polished a track across it and scratched level lines
            track = np.exp(-((z - STRIKE_Z - 0.002) / 0.010) ** 2) * (d < POCKET[2] + 0.001)
            c.mix(track * sstep(0.25, 0.6, c.noise(0.006, seed + 63, 2, (1, 0.3, 1))) * 0.85, L(0.46, 0.32, 0.13), rough=0.24, metal=1.0)
            scr = sstep(0.62, 0.72, c.noise(0.0014, seed + 64, 2, (1, 0.12, 1))) * np.exp(-((z - STRIKE_Z) / 0.016) ** 2)
            c.mix(scr * 0.6, L(0.55, 0.42, 0.20), rough=0.2)
            c.h -= (scr * 0.00005).astype(np.float32)
            for sz in (STRIKE_Z - 0.0225, STRIKE_Z + 0.0225):          # two painted-round screw heads
                r = np.hypot(d - STRIKE_D, z - sz)
                c.mix(1 - sstep(0.0036, 0.0042, r), L(0.12, 0.085, 0.035), rough=0.45)
                c.h += ((1 - sstep(0.0025, 0.0045, r)) * 0.0005).astype(np.float32)
                slot = line((d - STRIKE_D) * 0.6 + (z - sz) * 0.8 * (1 if sz > STRIKE_Z else -0.3), 0.0007) * (r < 0.0036)
                c.mix(slot, L(0.02, 0.016, 0.01), rough=0.7)
                c.h -= (slot * 0.0004).astype(np.float32)
                c.mix(line(r - 0.0048, 0.0011) * 0.7, L(0.04, 0.03, 0.015), rough=0.6)
            edge = np.minimum(np.minimum(d - (STRIKE_D - STRIKE_W / 2), STRIKE_D + STRIKE_W / 2 - d),
                              np.minimum(z - (STRIKE_Z - STRIKE_H / 2), STRIKE_Z + STRIKE_H / 2 - z))
            smear = (1 - sstep(0.0006, 0.0045, edge + (c.noise(0.008, seed + 65, 3) - 0.5) * 0.006))
            c.mix(smear * sstep(0.42, 0.56, c.noise(0.020, seed + 66, 2)), tone0 * 0.9, rough=0.42, metal=0.0)     # the brush ran onto it
            return
        if kind == 'wood':          # the latch hole: raw, dirty wood
            c.alb[...] = L(0.032, 0.022, 0.014)
            c.alb *= (1 + (c.noise(0.004, seed + 67, 3) - 0.5) * 0.8)[..., None].astype(np.float32)
            c.rough[...] = 0.85
            return

        # ---- coordinates on the board: l along it, a across it from the inner edge ----
        if casing:
            b = c.P[..., 1] if front else -WALL - c.P[..., 1]
            a = (z - zi) if head else (np.abs(x) - xi)
        else:
            a = (z - (H - PROUD)) if head else (np.abs(x) - hw)          # e: into the wall
            b = d
        l = x if head else z
        tone = tone0 * (1.0 + (((fs % 17) / 17.0) - 0.5) * 0.030)
        c.alb[...] = tone
        st = (0.04, 1, 1) if head else (1, 1, 0.04)
        fine = c.noise(0.0034, fs + 1, 2, st)
        mid = c.noise(0.0085, fs + 2, 2, st)
        lap = c.noise(0.038, fs + 3, 2, st)
        c.h += ((fine - 0.5) * 0.00030 + (mid - 0.5) * 0.00024 + (lap - 0.5) * 0.00010 + (c.noise(0.0022, fs + 4, 2) - 0.5) * 0.00005).astype(np.float32)
        old = sstep(0.67, 0.70, c.noise(0.012, fs + 41, 2)) * sstep(0.42, 0.68, c.noise(0.05, fs + 40, 2))
        c.h -= (old * 0.00016).astype(np.float32)                     # old chips painted over
        c.alb *= (1 + (mid - 0.5) * 0.050 + (lap - 0.5) * 0.065 + (fine - 0.5) * 0.025)[..., None].astype(np.float32)
        c.rough += ((fine - 0.5) * 0.12 + (c.noise(0.16, fs + 5, 3) - 0.5) * 0.24).astype(np.float32)
        c.mix(sstep(0.40, 0.75, c.noise(0.23, seed + 6, 3)) * (0.34 if front else 0.44), YELLOW)
        c.mix(sstep(0.56, 0.74, c.noise(0.070, fs + 7, 3, (1, 1, 0.5))) * 0.08, FINGER, rough=0.50)
        c.mix(sstep(0.855, 0.885, c.noise(0.0036, fs + 8, 2)) * sstep(0.52, 0.68, c.noise(0.15, fs + 18)) * 0.55, CRACK, rough=0.6)
        # ragged patches of a whiter, flatter touch-up
        tu = sstep(0.735, 0.750, c.noise(0.060, seed + 19, 3, (1, 1, 0.55)) + 0.06 * (c.noise(0.008, seed + 20, 2) - 0.5))
        c.mix(tu * 0.40, tone0 * L(1.05, 1.07, 1.11), rough=0.55)

        # ---- the yellowed older coat left in the inner corners, where the brush does not reach ----
        wob = (c.noise(0.012, fs + 9, 2) - 0.5) * 0.004
        thick = sstep(0.34, 0.66, c.noise(0.11, fs + 10, 2))
        corner = None
        if casing:
            corner = np.where(b < 0.0145, 1 - sstep(0.001, 0.007, b + wob), 0.0)                    # against wall or reveal
        elif nm.startswith('lin') and door:
            corner = 1 - sstep(0.000, 0.006, np.minimum(np.abs(d - 0.037), np.abs(d - 0.072)) + wob)
        elif nm.startswith('stop'):
            corner = 1 - sstep(0.001, 0.006, np.abs(a) + wob)
        if corner is not None:
            c.mix(corner * (0.14 + 0.46 * thick), tone0 * L(0.86, 0.76, 0.54), rough=0.55)
        if casing:
            # the caulk along the wall: uneven, grayer, split here and there
            wall_side = ((a > 0.040) | head) & (b < 0.006)
            cw = 0.0022 + 0.0028 * c.noise(0.035, fs + 11, 2)
            caulk = (1 - sstep(cw * 0.7, cw, b)) * wall_side * (a > 0.03)
            c.mix(caulk * 0.8, tone0 * L(0.93, 0.93, 0.95), rough=0.62)
            c.h += (caulk * (c.noise(0.006, fs + 12, 2)) * 0.0004).astype(np.float32)
            c.mix(line(b - cw * 0.8 + wob * 0.3, 0.0008) * sstep(0.55, 0.66, c.noise(0.06, fs + 13, 2)) * wall_side * (a > 0.03) * 0.85, CRACK, rough=0.8)
            # butt joint of head and side: filled with paint, cracked open in places
            if head:
                dj = a
                over = (np.abs(x) > xi - 0.001)
            else:
                dj = zi - z
                over = np.ones(x.shape, bool)
            jn = dj + (c.noise(0.008, seed + 14, 2) - 0.5) * 0.0009
            open_ = sstep(0.40, 0.62, c.noise(0.020, seed + 15 + (0 if front else 3), 2))
            face = (b > 0.0145) & over
            c.mix(line(jn, 0.0010 + 0.0008 * open_) * face * (0.30 + 0.65 * open_), CRACK * 0.8, rough=0.75)
            c.mix(line(jn - 0.0012, 0.0012) * face * open_ * 0.35, CREAM, rough=0.6)
            c.h -= (np.exp(-(jn / 0.0016) ** 2) * face * (0.00028 + 0.00030 * open_)).astype(np.float32)
            # paint lip and hair crack just inside the eased inner edge
            c.mix(line(a - 0.0042 + wob * 0.4, 0.0007) * sstep(0.60, 0.72, c.noise(0.09, fs + 16, 2, st)) * (b > 0.015) * 0.6, CRACK, rough=0.6)

        if head and casing:          # where the loaded brush left a lip along the bottom edge
            lip = np.exp(-((a - 0.0048 - (c.noise(0.05, fs + 27) - 0.5) * 0.003) / 0.0022) ** 2) * sstep(0.42, 0.66, c.noise(0.07, fs + 28)) * (b > 0.015)
            c.h += (lip * 0.00045).astype(np.float32)
            c.mix(lip * 0.22, YELLOW, rough=0.3)

        if head:
            film = sstep(0.020, 0.055, a) * sstep(0.35, 0.70, c.noise(0.09, fs + 62, 3)) * (b > 0.012 if casing else True)
            c.mix(film * 0.16, L(0.30, 0.22, 0.12), rough=0.6)
            c.mix(sstep(0.80, 0.85, c.noise(0.0028, fs + 63, 2)) * sstep(0.45, 0.65, c.noise(0.07, fs + 64)) * 0.6, CRACK, rough=0.7)
            rng = np.random.default_rng(fs + 65)
            for n in range(3 if casing else 0):
                sx, sa = rng.uniform(-xo + 0.03, xo - 0.03), rng.uniform(0.002, 0.012)
                r = np.hypot((x - sx) / rng.uniform(0.004, 0.009), (a - sa) / 0.0024) + (c.noise(0.004, fs + 66, 2) - 0.5) * 1.8
                k = (1 - sstep(0.8, 1.05, r)) * (b > 0.012)
                c.mix(k * 0.5, CREAM * L(1.15, 1.2, 1.3), rough=0.55)
                c.h -= (k * 0.0004).astype(np.float32)

        # ---- runs of paint ----
        rng = np.random.default_rng(fs + 30)
        if not head:
            for n in range(2):
                top = rng.uniform(0.35, 1.95)
                if casing:
                    px, cx = np.abs(x), xi + rng.uniform(0.006, 0.052)
                else:
                    px, cx = d, rng.uniform(0.010, 0.030) if rng.random() < 0.5 else rng.uniform(0.078, 0.110)
                ln = rng.uniform(0.04, 0.13)
                tear = streak(c, cx, top, 0.0040, ln, fs + 31 + n, across=px)
                drop = 1 - sstep(0.3, 1.0, np.hypot((px - cx) / 0.0042, (z - (top - ln * 0.62)) / 0.0075))
                c.h += (tear * 0.00030 + drop * 0.00048).astype(np.float32)
                c.mix(np.clip(tear + drop, 0, 1) * 0.28, YELLOW, rough=0.28)

        # ---- filled nail holes ----
        if casing:
            rng = np.random.default_rng(fs + 45)
            marks = (np.arange(0.12, zi, 0.40) if not head else np.arange(-xo + 0.06, xo, 0.36))
            for v0 in marks:
                for a0 in (0.014, 0.043):
                    show = rng.random()
                    nl = v0 + rng.uniform(-0.025, 0.025)
                    na = a0 + rng.uniform(-0.004, 0.004)
                    if show > 0.55:
                        continue
                    r = np.hypot((a - na) / 1.0, (l - nl) / 1.25) * (1 + (c.noise(0.003, fs + 46, 2) - 0.5) * 0.7)
                    fill = (1 - sstep(0.0024, 0.0034, r)) * (b > 0.015)
                    c.mix(fill * 0.45, tone0 * (L(1.05, 1.06, 1.09) if show < 0.3 else L(0.90, 0.88, 0.82)), rough=0.66)
                    c.h -= (fill * 0.00012).astype(np.float32)
                    c.mix((1 - sstep(0.0004, 0.0011, r)) * (show > 0.4) * (b > 0.015) * 0.5, CRACK, rough=0.7)

        # ---- which arrises hands, hips and the vacuum reach ----
        if casing:
            d_in = np.hypot(a, np.maximum(0.019 - b, 0) * 0.35)        # distance from the inner arris
            d_out = np.maximum(0.057 - a, 0)
        elif nm.startswith('lin'):
            d_in = np.hypot(a, d + PROUD) if front else d
            d_in = np.minimum(np.hypot(np.minimum(a, 0.02), d + PROUD), np.hypot(np.minimum(a, 0.02), WALL + PROUD - d))
            d_out = None
        else:
            d_in = np.hypot(a + 0.0127, d - 0.037)
            d_out = None

        # ---- chips through the coats ----
        rag = (c.noise(0.0110, fs + 50, 3) - 0.5) * 0.0075 + (c.noise(0.0035, fs + 51, 2) - 0.5) * 0.0014
        low = sstep(0.06, 0.13, z) * (1 - sstep(0.80, 1.00, z))
        seam = np.maximum(d_in, 0) + rag
        run_ = sstep(0.60 - 0.07 * it['chips'], 0.66 - 0.07 * it['chips'], c.noise(0.045, fs + 52, 3, (1, 1, 0.5) if not head else (0.5, 1, 1))) * low
        if head:
            run_ = run_ * 0.0
        fat = 0.35 + 1.45 * c.noise(0.022, fs + 60, 2)
        stack = lambda dist, gate: [(1 - sstep(w - 0.0004, w + 0.0004, dist / fat)) * gate for w in (0.0046, 0.0022, 0.0013)]
        chips = stack(seam, run_)
        for kb, side, kz, half, depth in knocks:
            if kb != board:
                continue
            if casing:
                q = a if side == 0 else 0.057 - a
                near = (b > 0.012)
            elif nm.startswith('lin'):
                q = np.hypot(np.minimum(np.maximum(a, 0), 0.02), (d + PROUD) if side == 0 else (WALL + PROUD - d))
                near = True
            else:
                q = np.hypot(a + 0.0127, d - 0.037)
                near = True
            r = np.hypot(q / (0.0042 + depth * 2.6), (z - kz) / (half * 1.05)) + (c.noise(0.0085, fs + 53, 3) - 0.5) * 1.5 + (c.noise(0.0025, fs + 54, 2) - 0.5) * 0.3
            for i, lim in enumerate((1.05, 0.58, 0.40)):
                chips[i] = np.maximum(chips[i], (1 - sstep(lim - 0.08, lim + 0.08, r)) * near)
        # each break its own age: some long since gone dull, some fresh
        age = c.noise(0.055, fs + 61, 2)
        c.mix(chips[0], CREAM + (tone - CREAM) * sstep(0.45, 0.62, age)[..., None] * 0.6, rough=0.48)
        greenish = sstep(0.46, 0.58, c.noise(0.030, fs + 59, 2))          # the green coat survives only in places
        c.mix(chips[1], CREAM * L(0.78, 0.74, 0.70), rough=0.55)
        c.mix(chips[1] * greenish, GREEN * 0.55 + CREAM * 0.45, rough=0.52)
        c.mix(chips[2], BAREWOOD, rough=0.72)
        grain = c.noise(0.0022, fs + 56, 2, st)
        c.mix(chips[2] * sstep(0.48, 0.66, grain), BAREWOOD * 0.55, rough=0.8)
        c.mix(chips[2] * sstep(0.52, 0.34, grain) * 0.7, BAREWOOD * 1.9, rough=0.7)
        c.h += (chips[2] * (grain - 0.5) * 0.00012).astype(np.float32)
        # dirt has found the edge of every break
        c.mix(np.clip(chips[0] * 4 * (1 - chips[0]), 0, 1) * 0.30, CRACK, rough=0.6)
        c.h -= (chips[0] * 0.00024 + chips[1] * 0.00016 + chips[2] * 0.00020).astype(np.float32)
        # nicks on the faces: short, lying any way, down to the cream coat
        rng = np.random.default_rng(fs + 57)
        for n in range(int((7 if casing or nm.startswith('lin') else 3) * it['chips'])):
            nz = 0.14 + 0.85 * rng.random() ** 1.2
            na = rng.uniform(0.005, 0.052) if casing else rng.uniform(0.0, 0.118)
            ang = rng.normal(0, 0.9)
            u = ((z - nz) * math.cos(ang) + ((a if casing else d) - na) * math.sin(ang))
            v = (-(z - nz) * math.sin(ang) + ((a if casing else d) - na) * math.cos(ang))
            r = np.hypot(u / rng.uniform(0.004, 0.012), v / rng.uniform(0.0011, 0.0024)) + (c.noise(0.003, fs + 58, 2) - 0.5) * 1.5
            k = (1 - sstep(0.75, 1.05, r)) * (not head)
            c.mix(k * 0.85, CREAM if rng.random() < 0.7 else BAREWOOD, rough=0.55)
            c.h -= (k * 0.00025).astype(np.float32)

        # ---- hands ----
        latch = 1.0 if part == 'R' else 0.45 if door else 0.85
        smear = c.noise(0.010, fs + 70, 3, (1, 1, 0.16))
        warp = (c.noise(0.030, fs + 71, 3, (1, 1, 0.3)) - 0.5) * 0.5
        hand_c = L(0.270, 0.165, 0.066)
        if not head:
            band = np.exp(-((z - 1.12 - (0.06 if not front else 0.0)) / 0.21) ** 2)
            reach = np.exp(-np.maximum(d_in + warp * 0.012, 0) / (0.020 if casing else 0.020))
            g = band * reach * (0.95 + 0.9 * (smear - 0.5) + 0.5 * warp)
            c.mix(np.clip(g, 0, 1) * 0.62 * it['hand'] * latch, hand_c, rough=0.24)
            c.mix(np.clip(band * reach * sstep(0.52, 0.76, c.noise(0.014, fs + 72, 3, (1, 1, 0.3))), 0, 1) * 0.42 * it['hand'] * latch, L(0.11, 0.072, 0.038), rough=0.28)
            wide = band * np.exp(-np.maximum(d_in, 0) / 0.05) * sstep(0.40, 0.68, c.noise(0.045, fs + 75, 3, (1, 1, 0.6)))
            c.mix(wide * 0.13 * it['hand'] * latch, hand_c, rough=0.36)
            # single prints, further from the edge
            rng = np.random.default_rng(fs + 73)
            for n in range(int(5 * it['hand'] * latch)):
                pz = rng.uniform(0.95, 1.38)
                if casing:
                    pu, px = rng.uniform(0.004, 0.040), a
                else:
                    pu, px = rng.uniform(0.004, 0.034), d
                tilt = rng.uniform(-0.9, 0.9)
                r = np.hypot(((px - pu) * math.cos(tilt) - (z - pz) * math.sin(tilt)) / 0.0048, ((px - pu) * math.sin(tilt) + (z - pz) * math.cos(tilt)) / 0.0100) + (c.noise(0.0018, fs + 74, 2, (1, 1, 3.0)) - 0.5) * 1.8
                c.mix((1 - sstep(0.4, 1.1, r)) * rng.uniform(0.06, 0.16), hand_c, rough=0.22)

        # ---- the lowest 15 cm: mop, shoes, the vacuum cleaner ----
        ragged = (c.noise(0.045, fs + 80, 3) - 0.5) * 0.05
        veil = (1 - sstep(0.0, 0.12, z + ragged)) * (0.45 + 0.55 * sstep(0.35, 0.65, c.noise(0.016, fs + 81, 3)))
        c.mix(veil * 0.60 * it['scuff'], MOP, rough=0.66)
        c.mix(line(z - 0.026 - ragged * 0.35, 0.006) * sstep(0.35, 0.65, c.noise(0.09, fs + 82)) * 0.45, MOP * 0.7, rough=0.7)
        c.mix((1 - sstep(0.002, 0.016, z + ragged * 0.2)) * 0.6, L(0.085, 0.064, 0.042), rough=0.8)
        if not head:
            rng = np.random.default_rng(fs + 85)
            scrape = c.noise(0.0028, fs + 87, 2)
            wb = (c.noise(0.012, fs + 86) - 0.5) * 0.006
            across = np.abs(x) - xi if casing else d
            for n in range(int(22 * it['scuff'])):
                vac = rng.random() < 0.6              # the vacuum's bumper leaves level strokes about 6 cm up
                sz = rng.normal(0.062, 0.010) if vac else abs(rng.normal(0.045, 0.040))
                sa = abs(rng.normal(0.0, 0.028)) if casing else rng.uniform(0.0, 0.110)
                ang = rng.uniform(-0.12, 0.12) if vac else rng.uniform(-0.8, 0.8)
                half, wid = rng.uniform(0.003, 0.018), rng.uniform(0.0007, 0.0030)
                u = (across - sa) * math.cos(ang) + (z - sz) * math.sin(ang)
                v = -(across - sa) * math.sin(ang) + (z - sz) * math.cos(ang)
                taper = np.clip(1 - np.abs(u) / half, 0, 1) ** 0.5
                k = (1 - sstep(0.2, 1.3, np.abs(v + wb * 0.5) / np.maximum(wid * taper, 1e-5))) * (taper > 0)
                k = k * (0.30 + 0.70 * sstep(0.34, 0.66, scrape))
                c.mix(k * rng.uniform(0.15, 0.62), L(0.085, 0.070, 0.055) if rng.random() < 0.65 else L(0.17, 0.16, 0.16), rough=0.6)
                c.h -= (k * 0.00012).astype(np.float32)
            cloud = np.exp(-((z - 0.060) / 0.028) ** 2) * np.exp(-np.maximum(d_in, 0) / 0.022)
            c.mix(cloud * sstep(0.30, 0.70, c.noise(0.018, fs + 89, 3)) * 0.38 * it['scuff'], L(0.19, 0.15, 0.10), rough=0.6)
            # grey bumps on the corner
            c.mix(np.exp(-((z - 0.065) / 0.018) ** 2) * np.exp(-np.maximum(d_in, 0) / 0.008) * sstep(0.42, 0.66, c.noise(0.009, fs + 88, 3)) * 0.75, L(0.10, 0.095, 0.09), rough=0.55)

        # ---- what a door leaves on its frame ----
        if door and nm == 'lin_R':
            # the latch bolt drags across the edge of the jamb before it clicks
            for k_, (dz, dark, wdt) in enumerate(((0.001, 0.75, 0.0014), (-0.006, 0.5, 0.0009), (0.008, 0.45, 0.0008), (-0.012, 0.3, 0.0012))):
                curve = z - STRIKE_Z - dz - 0.006 * ((d - 0.008) / 0.012) ** 2 * (1 if dz > 0 else -1) * 0.4
                along = sstep(-0.0012, 0.001, d) * (1 - sstep(STRIKE_D - STRIKE_W / 2 - 0.001, STRIKE_D - STRIKE_W / 2 + 0.001, d))
                k = line(curve + (c.noise(0.004, seed + 90 + k_) - 0.5) * 0.001, wdt) * along
                c.mix(k * dark, L(0.075, 0.055, 0.032), rough=0.45)
                c.h -= (k * 0.00018).astype(np.float32)
            halo = np.exp(-((z - STRIKE_Z) / 0.07) ** 2) * (1 - sstep(0.0, 0.04, d)) * sstep(0.3, 0.65, c.noise(0.015, seed + 95, 3))
            c.mix(halo * 0.42 * it['hand'], FINGER, rough=0.3)
        if door and nm == 'lin_L':
            # the jamb flaps of the three butt hinges, let in and painted over
            for zc in HINGE_Z:
                du, dv = np.abs(d - 0.016) - 0.0150, np.abs(z - zc) - 0.0445
                box = np.maximum(du, dv) + (c.noise(0.006, seed + 96, 2) - 0.5) * 0.0008
                c.mix(line(box, 0.0009) * (0.35 + 0.45 * sstep(0.4, 0.65, c.noise(0.02, seed + 97, 2))), CRACK, rough=0.6)
                c.h -= (line(box, 0.0018) * 0.00035).astype(np.float32)
                for sd, sz in ((0.008, -0.030), (0.022, 0.0), (0.008, 0.030)):
                    r = np.hypot(d - sd, z - zc - sz)
                    c.h += ((1 - sstep(0.003, 0.0045, r)) * 0.00035).astype(np.float32)
                    c.mix(line(z - zc - sz - (d - sd) * 0.7, 0.0007) * (r < 0.0033) * 0.5, CRACK, rough=0.6)
                c.mix((box < 0) * sstep(0.62, 0.72, c.noise(0.005, seed + 98, 3)) * 0.7, L(0.085, 0.060, 0.030), rough=0.45, metal=0.5)
        if nm.startswith('stop'):
            face = (np.abs(d - 0.037) < 0.0012)
            c.mix(face * sstep(0.42, 0.66, c.noise(0.05, fs + 99, 3)) * line(a + 0.006, 0.004) * 0.5, FINGER, rough=0.45)

        # ---- one thing of its own for some ----
        ex = it['extra']
        if ex == 'pencil' and nm == 'casF_L':          # somebody's height, ticked off over some years
            rng = np.random.default_rng(seed + 120)
            for i, pz in enumerate((0.964, 1.041, 1.102, 1.187, 1.236, 1.318)):
                half = rng.uniform(0.007, 0.012)
                u = a - 0.012 - rng.uniform(-0.003, 0.004)
                k = line(z - pz - u * rng.uniform(-0.12, 0.12), 0.0009) * (np.abs(u) < half) * (b > 0.015)
                c.mix(k * (0.45 + 0.4 * c.noise(0.0012, seed + 121 + i, 2)), L(0.07, 0.07, 0.075), rough=0.35)
                for j in range(3):          # a scrawl beside it (not writing)
                    k2 = line(np.hypot(a - 0.030 - 0.006 * j - rng.uniform(0, 0.002), z - pz - rng.uniform(-0.002, 0.003)) - 0.0022, 0.0007) * (c.noise(0.003, seed + 130 + i + j) > 0.42)
                    c.mix(k2 * 0.45 * (b > 0.015), L(0.08, 0.08, 0.09), rough=0.35)
        if ex == 'tape' and nm == 'casF_R':          # the glue of old tape and two pin holes
            u, v = np.abs(a - 0.028) - 0.016, np.abs(z - 1.505 - (a - 0.028) * 0.12) - 0.011
            box = np.maximum(u, v) + (c.noise(0.005, seed + 122) - 0.5) * 0.002
            c.mix((1 - sstep(-0.001, 0.001, box)) * 0.35 * (b > 0.015), L(0.42, 0.29, 0.10), rough=0.2)
            c.mix(line(box, 0.0016) * 0.45 * sstep(0.4, 0.6, c.noise(0.008, seed + 123)) * (b > 0.015), FINGER, rough=0.3)
        if ex == 'pet' and nm in ('casB_L', 'casF_R'):          # claws, where something waited at the door
            rng = np.random.default_rng(seed + 124)
            base = 0.36 if nm == 'casB_L' else 0.27
            for i in range(9 if nm == 'casB_L' else 4):
                sa, sz = rng.uniform(0.004, 0.040), base + rng.uniform(-0.05, 0.06)
                u = z - sz
                v = (a - sa) - u * rng.uniform(0.05, 0.3)
                k = line(v, 0.0009) * np.clip(1 - (u / rng.uniform(0.018, 0.04)) ** 2, 0, 1) * (b > 0.014)
                c.mix(k * 0.75, CREAM * 0.75, rough=0.6)
                c.h -= (k * 0.0003).astype(np.float32)
        if ex == 'filled' and nm == 'casF_L':          # two screws once, and a patch that never matched
            for sz in (1.44, 1.52):
                r = np.hypot(a - 0.030, z - sz) * (1 + (c.noise(0.003, seed + 125) - 0.5) * 0.6)
                c.mix((1 - sstep(0.004, 0.0052, r)) * 0.85 * (b > 0.015), tone0 * L(1.10, 1.12, 1.18), rough=0.7)
                c.h -= ((1 - sstep(0.002, 0.006, r)) * 0.0004 * (b > 0.015)).astype(np.float32)

        # ---- dust on what faces up ----
        up = sstep(0.20, 0.75, c.N[..., 2])
        c.mix(up * (0.55 + 0.35 * sstep(0.3, 0.7, c.noise(0.05, fs + 95, 2))), DUSTC, rough=0.92)
    return paint
