// Copyright Epic Games, Inc. All Rights Reserved.
// Modified Code under the Unreal Engine EULA (LICENSE.txt).
// Ported from Unreal Engine 5.9.0, 3eff67728f3af055923319b71972e86b39cc77bd.
// See ../../LICENSE.md for the upstream paths, adaptations and scope.

// LumenReflectionsCombine.ush 29-40, LumenReflections.cpp 134-138.
// Earth supplies the existing opaque trace ceiling in perceptual roughness.
fn lr_trace_share(roughness: f32, limit: f32) -> f32 {
    return clamp((limit - roughness) * 10., 0., 1.);
}
