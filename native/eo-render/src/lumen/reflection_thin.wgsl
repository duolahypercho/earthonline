// Copyright Epic Games, Inc. All Rights Reserved.
// Modified Code under the Unreal Engine EULA (LICENSE.txt).
// Ported from Unreal Engine 5.9.0, 3eff67728f3af055923319b71972e86b39cc77bd.
// See ../../LICENSE.md for the upstream paths, adaptations and scope.

// ThinTranslucentCommon.ush 20-47, ThinTranslucentTransmittance.ush 15-37,
// BRDF.ush 404-411. Earth supplies neutral normal-incidence absorption,
// full geometric coverage, no opaque top layer and a dielectric surrounded
// by air. The two factors describe the first pass into and out of the glass.
// Omitted internal returns are distinct from extinction inside the material.
fn lr_sheet_f0(ior: f32) -> f32 {
    let q = (ior - 1.) / (ior + 1.);
    return q*q;
}

fn lr_sheet_transmission(f0: f32, ndv: f32, absorption: f32) -> f32 {
    if (absorption >= 1.) { return 0.; }
    let cosine = saturate(abs(ndv) + 1e-5);
    let x = 1. - cosine;
    let x2 = x*x;
    let f = mix(f0, saturate(50. * f0), x2*x2*x);
    let medium = exp(log(1. - absorption) / cosine);
    return medium * (1. - f) * (1. - f);
}
