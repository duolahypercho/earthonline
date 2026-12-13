#!/usr/bin/env python3
"""Compare metal_panel.rs sweeps to a finite-area off-screen emitter.

Run from native with python3 -B tools/critic/panel_sweep.py target/metal-verified --check.
Reads files only. --frames sends per-frame CSV to stdout. --hdr-only skips PNGs.
The comparison uses separable Smith GGX single scattering plus an approximate
white-furnace energy return. The broad term is an estimate.
Use --check for the candidate motion limits. PNG inspection needs Pillow.
"""
import sys
sys.dont_write_bytecode = True

import argparse
import csv
import math
from functools import lru_cache
from pathlib import Path
from statistics import mean

FOCAL = 120 / math.tan(math.pi / 6)
ROUGH = 0.38
F0 = 0.80
BRUSHED = 5
NAMES = ["rough", "above", "near_low", "copper", "polished",
         "brushed", "paint", "near_high", "below", "wall"]


@lru_cache(None)
def gauss(n):
    """Gauss-Legendre nodes on [0,1]."""
    nodes = []
    for j in range(n):
        x = math.cos(math.pi * (j + 0.75) / (n + 0.5))
        for _ in range(24):
            f, g = 1.0, 0.0
            for i in range(1, n+1):
                g, f = f, ((2*i-1)*x*f - (i-1)*g)/i
            h = n*(x*f-g)/(x*x-1)
            if abs(f/h) < 2e-15:
                break
            x -= f/h
        nodes.append(((x+1)*0.5, 1/((1-x*x)*h*h)))
    return nodes


def smith(c):
    return 2*c/(c + math.sqrt(ROUGH**4 + (1-ROUGH**4)*c*c))


@lru_cache(None)
def return_brdf(nv, n):
    """Hemispherical white and Schlick bias terms via GGX NDF inversion."""
    gv = smith(nv)
    sv = math.sqrt(1-nv*nv)
    angles = [(math.cos(math.pi*t), w) for t,w in gauss(n)]
    white = bias = 0.0
    for k in range(16):
        lo, hi = 1-0.25**k, 1-0.25**(k+1)
        for x,w in gauss(n):
            u = lo + x*(hi-lo)
            nh = math.sqrt((1-u)/(1+(ROUGH**4-1)*u))
            sh = math.sqrt(1-nh*nh)
            for cp,dt in angles:
                vh = nv*nh + sv*sh*cp
                nl = 2*vh*nh - nv
                if nl <= 0:
                    continue
                scale = gv*smith(nl)*vh*w*(hi-lo)*dt/(nv*nh)
                white += scale
                bias += scale*(1-vh)**5
    fss = white*F0 + bias*(1-F0)
    frac = (1-white)*(F0 + (1-F0)/21)
    return fss*frac/(1-frac)/math.pi


def subdivide(lo, hi, mirror, n):
    cuts = [lo,hi]
    for k in range(12):
        d = 16*ROUGH**2 * 2**k
        cuts.extend(x for x in (mirror-d, mirror+d) if lo < x < hi)
    if lo < mirror < hi:
        cuts.append(mirror)
    cuts.sort()
    return [(a+x*(b-a),w*(b-a))
            for a,b in zip(cuts,cuts[1:]) for x,w in gauss(n)]


@lru_cache(None)
def integrate(center, n):
    """Exact fixture pixel centers for Image.patch(BRUSHED, true).
    z=-5 receiver, z=3 emitter of radiance 4, eye-relative y in [-13,13].
    """
    single = broad = 0.0
    for y in range(129,135):
        for x in range(238,242):
            px = (x+0.5-192)*5/FOCAL
            py = (120-y-0.5)*5/FOCAL
            nv = 5/math.sqrt(px*px+py*py+25)
            vx, vy = -px*nv/5, -py*nv/5
            gv = smith(nv)
            brdf = return_brdf(nv, n*3)
            xnodes = subdivide(center-0.65,center+0.65,px*13/5,n)
            ynodes = subdivide(-13,13,py*13/5,n)
            for xx,wx in xnodes:
                du = xx-px
                for yy,wy in ynodes:
                    dv = yy-py
                    d2 = 64+du*du+dv*dv
                    nl = 8/math.sqrt(d2)
                    vh = math.sqrt(0.5*(1+nl*(vx*du/8+vy*dv/8+nv)))
                    nh = (nv+nl)/(2*vh)
                    fresnel = F0+(1-F0)*(1-vh)**5
                    d = ROUGH**4/(math.pi*(1-(1-ROUGH**4)*nh*nh)**2)
                    de = 4*nl*nl*wx*wy/d2
                    single += fresnel*gv*smith(nl)*d*de/(4*nv*nl)
                    broad += brdf*de
    return single/24,broad/24


def inverse_preview(byte):
    s = byte/255
    y = s/12.92 if s < 0.04045 else ((s+0.055)/1.055)**2.4
    if y >= 1:
        raise ValueError("Clipped preview, no reliable inversion")
    return y/(1-y)


LUT = [inverse_preview(i) for i in range(255)]


def analyze(root, profile, options):
    with (root/(profile+"-sweep.csv")).open() as src:
        rows = list(csv.DictReader(src))
    if len(rows) != 72:
        raise ValueError(f"Expected 72 frames, found {len(rows)}")
    states = ["moving"]*49 + ["blocked"]*6 + ["restored"]*11 + ["off"]*6
    previous_copper = None
    for i,row in enumerate(rows):
        if int(row["frame"]) != i or row["state"] != states[i]:
            raise ValueError(f"Invalid sequence at {i}")
        for k in row.keys() - {"state","frame"}:
            row[k] = float(row[k])
            if not math.isfinite(row[k]):
                raise ValueError(f"Non-finite {k} at {i}")
        center = (min(i,48)-24)/8
        if abs(row["panel_m"]-center) > 1e-6:
            raise ValueError(f"Unexpected panel position at {i}")
        expected = 192+center*FOCAL/13
        if abs(row["expected_px"]-expected)>0.0001:
            raise ValueError(f"Unexpected projection at {i}")
        lit = states[i] in ("moving","restored")
        row["mirror_error_px"] = row["measured_px"]-expected if lit else None
        single,broad = integrate(center,options.order) if lit else (0.0,0.0)
        row.update(single=single,broad=broad,reference=single+broad,
                   ratio=row["brushed_red"]/(single+broad) if lit else None)
        if options.hdr_only:
            continue
        from PIL import Image
        with Image.open(root/f"{profile}-sweep-{i:03}.png") as img:
            if img.size != (384,240):
                raise ValueError(f"Unexpected frame dimensions at {i}")
            red = img.getchannel("R")
        row["preview_peak"] = red.getextrema()[1]
        for j,name in enumerate(NAMES):
            band = red.crop((0,24*j+4,384,24*j+20))
            x = round(expected)
            row[name+"_zero_pct"] = band.crop((x-24,0,x+24,16)).histogram()[0]/7.68
            if j in (3,4,5):
                data = band.tobytes()
                if 255 in data:
                    raise ValueError(f"Clipped preview at frame {i}, strip {j}")
                values = [LUT[b] for b in data]
                total = sum(values)
                mid = sum((k%384+0.5)*v for k,v in enumerate(values))/total if total else None
                row[name+"_offset_px"] = mid-expected if mid is not None and lit else None
                if name == "copper":
                    # Exclude the moving witness box in both frames. This
                    # leaves true broad wings and any isolated bright flashes.
                    row["copper_wing_mse"] = None
                    if previous_copper is not None and i < 49:
                        prev, prev_x = previous_copper
                        row["copper_wing_mse"] = mean(
                            (a-b)**2 for k,(a,b) in enumerate(zip(values,prev))
                            if min(abs(k%384+.5-expected), abs(k%384+.5-prev_x)) > 24)
                    previous_copper = (values, expected)
    return rows


def summarize(profile,rows,options):
    motion = rows[:49]
    lit = motion + rows[55:66]
    dark = rows[49:55] + rows[66:]
    expected = sum(t["reference"] for t in motion)
    series = [t["brushed_red"] for t in motion]
    delta = [abs(a-b) for a,b in zip(series,series[1:])]
    rms = math.sqrt(mean((t["brushed_red"]-t["reference"])**2 for t in motion))
    worst = max(abs(t["mirror_error_px"]) for t in lit)
    print(f"{profile}   polished mirror max error {worst:.6f} px")
    for key in ("mirror_peak","brushed_red","copper_red","paint_red"):
        peak = max(abs(t[key]) for t in dark)
        print(f"  blocked/off max abs {key} {peak:.8g}")
    print(f"  moving brushed sum {sum(series):.6f} / {expected:.6f} = {sum(series)/expected:.3%}, RMS {rms:.6f}")
    print("  frames below 50%,25%,10% of reference",*[sum(t["ratio"]<c for t in motion) for c in (0.5,0.25,0.1)])
    print(f"  largest step {max(delta):.6f} at {1+delta.index(max(delta))}, steps >0.10 {sum(v>0.1 for v in delta)}")
    print("  frame   single    broad   reference   measured   ratio")
    for i in (0,24,43,44,45,48,55,65):
        t = rows[i]
        print(f"  {i:5d} " + " ".join(f"{t[k]:9.6f}" for k in ("single","broad","reference","brushed_red","ratio")))
    if not options.hdr_only:
        print("  Preview offsets in px averaged over 49 moving frames, inverse-tonemapped red")
        for name in ("polished","copper","brushed"):
            print(f"  {name:12} {mean(t[name+'_offset_px'] for t in motion):+.4f}")
        wing_rms = math.sqrt(mean(t["copper_wing_mse"] for t in motion[1:]))
        print(f"  Copper frame-to-frame RMS outside moving 48 px box {wing_rms:.6f}")
        print("  Preview red8 == 0 in 48x16 moving boxes, percent")
        print("  strip          mean      max  frame   reveal   end")
        for name in NAMES:
            k = name+"_zero_pct"
            z = [t[k] for t in motion]
            print(f"  {name:12} {mean(z):7.3f} {max(z):8.3f} {z.index(max(z)):6d} {rows[55][k]:7.3f} {rows[65][k]:7.3f}")


def check_surface(rows):
    """Fail the opt-in candidate on loss of energy, flicker or a stuck reflection."""
    moving, dark = rows[:49], rows[49:55] + rows[66:]
    lit = moving + rows[55:66]
    failures = []
    if max(abs(t["mirror_error_px"]) for t in lit) > 2 or min(t["mirror_peak"] for t in lit) <= 1:
        failures.append("mirror tracking")
    for key in ("mirror_peak", "brushed_red", "copper_red", "paint_red"):
        if max(abs(t[key]) for t in dark) >= .01:
            failures.append(key + " shutter or power residual")
    # Use the panel integration tolerance for energy over the entire sweep.
    ratio = sum(t["brushed_red"] for t in moving) / sum(t["reference"] for t in moving)
    if not .8 <= ratio <= 1.2:
        failures.append(f"integrated brushed radiance {ratio:.1%} of reference")
    # At this speed the panel moves one reflection texel per frame. A jump
    # in error exceeding a quarter of peak radiance is a visible flash.
    residual = [t["brushed_red"]-t["reference"] for t in moving]
    peak = max(t["reference"] for t in moving)
    if max(abs(a-b) for a,b in zip(residual, residual[1:])) > .25*peak:
        failures.append("brushed reflection step")
    if abs(rows[55]["brushed_red"] - peak) > .2*peak:
        failures.append("first frame after revealing the panel")
    # At reveal the emitter is stationary over the right-hand witness.
    # Compare the first three frames individually so a late recovery
    # cannot offset the missing energy on the first visible frame.
    from panel_reference import integrate as panel_integral
    # Test motion separately from reveal. The reflected 1.3 m panel
    # overlaps the four-pixel witness at x=240 as it approaches from left.
    # A long history can pass the stationary check while losing that edge.
    approach = [t for t in moving if abs(t["expected_px"] - 240) < .65*FOCAL/13 + 2]
    incoming = sum(panel_integral(NAMES.index("copper"), .12, .955, 16, center=t["panel_m"])
                   for t in approach)
    ratio = sum(t["copper_red"] for t in approach) / incoming
    if not .8 <= ratio <= 1.2:
        failures.append(f"approaching copper radiance {ratio:.1%} of reference")
    offsets = [t["copper_offset_px"] for t in moving]
    if any(x is None for x in offsets) or abs(mean(offsets)) > 2:
        failures.append("copper reflection trails by more than one reflection texel")
    copper = panel_integral(NAMES.index("copper"), .12, .955, 32)
    for t in rows[55:58]:
        ratio = t["copper_red"] / copper
        if abs(ratio - 1) > .2:
            failures.append(f"copper reveal frame {t['frame']} at {ratio:.1%} of reference")
    # All of these patches see the panel across their entire width.
    # A black cluster covering 1% of even one patch is a regression.
    for name in ("rough", "above", "near_low", "brushed", "paint", "near_high", "below", "wall"):
        if max(t[name+"_zero_pct"] for t in lit) >= 1:
            failures.append(name + " missing illumination")
    if failures:
        raise SystemExit(", ".join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--profile",choices=("legacy","surface","both"),default="both")
    parser.add_argument("--order",type=int,default=6)
    parser.add_argument("--hdr-only",action="store_true")
    parser.add_argument("--frames",action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check and (args.hdr_only or args.profile == "legacy"):
        parser.error("--check needs the surface profile with PNGs")
    if not 2 <= args.order <= 32:
        parser.error("--order must be 2..32")
    writer = None
    for profile in (("legacy","surface") if args.profile=="both" else (args.profile,)):
        rows = analyze(args.root,profile,args)
        if args.frames:
            if writer is None:
                writer = csv.DictWriter(sys.stdout,fieldnames=["profile",*rows[0]])
                writer.writeheader()
            for row in rows:
                writer.writerow(dict(profile=profile,**row))
        else:
            summarize(profile,rows,args)
        if args.check and profile == "surface":
            check_surface(rows)


if __name__ == "__main__":
    main()
