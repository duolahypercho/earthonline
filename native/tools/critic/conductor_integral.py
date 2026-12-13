"""Generate the split-sum fit for rough conductors in look_common.wgsl.

Uniform midpoint quadrature over a hemisphere of incident directions.
Display the residual on a second grid between the fit nodes.
"""
import math


def integrate(nv, rough, n):
    a2 = rough**4
    gv = math.sqrt(a2 + (1-a2)*nv*nv)
    sv = math.sqrt(1-nv*nv)
    cosines = [math.cos((i+.5)*math.pi/(n*2)) for i in range(n*2)]
    energy = bias = 0.
    for j in range(n):
        nl = (j+.5)/n
        smith = nl*gv + nv*math.sqrt(a2+(1-a2)*nl*nl)
        k = nl*a2/smith
        sin = sv*math.sqrt(1-nl*nl)
        h = (a2-1)*(nl+nv)**2*.5
        for c in cosines:
            u = 1 + nl*nv + sin*c
            e = k/(1+h/u)**2
            energy += e
            bias += e*(1-math.sqrt(.5*u))**5
    return energy/(2*n*n), bias/(2*n*n)


def basis(nv, rough):
    return [((rough-.75)*4)**i * (1-nv)**j for j in range(4) for i in range(4)]


def fit(grid, k, basis):
    # Solve the small system in double precision. QR is unnecessary at this order.
    rows = [basis(nv, r)+[val[k]] for nv,r,val in grid]
    matrix = [[sum(z[i]*z[j] for z in rows) for j in range(17)] for i in range(16)]
    for i in range(16):
        matrix[i] = [x/matrix[i][i] for x in matrix[i]]
        for j in range(16):
            if i != j:
                matrix[j] = [x-matrix[j][i]*v for x,v in zip(matrix[j],matrix[i])]
    return [round(z[-1],7) for z in matrix]


def samples(n, mid):
    for j in range(n+1-mid):
        for i in range(n+1-mid):
            nv = 1 - .85*(i+.5*mid)/n
            r = .5 + .5*(j+.5*mid)/n
            yield nv, r, integrate(nv, r, 80 if not mid else 96)


def glossy_integral(nv, rough, n):
    """Importance transform a GGX half vector for narrow lobes.

    The CDF of projected area is tan(theta)^2 / (alpha^2 + tan(theta)^2).
    Change variables from light to half-vector with dL = 4 V.H dH.
    """
    a2 = rough**4
    gv = math.sqrt(a2 + (1-a2)*nv*nv)
    sv = math.sqrt(1-nv*nv)
    cosines = [math.cos((i+.5)*math.pi/n) for i in range(n)]
    energy = bias = 0.
    for j in range(n):
        # u = 1 - t^2 puts extra samples in the tail of the distribution.
        t = (j+.5)/n
        nh = t/math.sqrt(t*t+a2*(1-t*t))
        lateral = sv*math.sqrt(max(0., 1-nh*nh))
        for c in cosines:
            vh = nv*nh + lateral*c
            nl = 2*nh*vh-nv
            if nl <= 0:
                continue
            smith = nl*gv + nv*math.sqrt(a2+(1-a2)*nl*nl)
            e = 4*t*vh*nl/(nh*smith)
            energy += e
            bias += e*(1-vh)**5
    return energy/(n*n), bias/(n*n)


def glossy_basis(nv, rough):
    x = 4*rough*rough
    y = (1-nv)/(1+nv)
    return [x**(i+2)*y**j for j in range(4) for i in range(4)]


def glossy_samples(n, mid):
    for j in range(n+1-mid):
        for i in range(n+1-mid):
            nv = 1 - .85*(i+.5*mid)/n
            # Concentrate fit nodes near the endpoints, especially the
            # handover to the wider lobe. Validate on a uniform grid.
            r = .52*(j+.5)/n if mid else .26*(1-math.cos(math.pi*j/n))
            energy, bias = glossy_integral(nv, r, 128 if not mid else 192)
            # Use the mirror limit with a correction in alpha squared.
            yield nv, r, (energy-1, bias-(1-nv)**5)


def report(samples, basis, n):
    train, test = list(samples(n, 0)), list(samples(n, 1))
    if samples is glossy_samples:
        # Give the grazing boundary extra weight. Errors peak at the
        # endpoint of this interval, between the usual validation nodes.
        test += list(glossy_samples(32, 0))
        train += 5 * [row for row in train if row[0] < .16]
    for index, name in enumerate(["directional albedo", "Fresnel bias"]):
        coefs = fit(train, index, basis)
        error = max(abs(sum(a*b for a,b in zip(coefs,basis(v,r)))-val[index]) for v,r,val in test)
        print(name, "max error", error)
        for i in range(0,len(coefs),4):
            print(coefs[i:i+4])


if __name__ == "__main__":
    report(samples, basis, 13)
    report(glossy_samples, glossy_basis, 15)
