// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement in LICENSE.md
// (https://www.unrealengine.com/eula), unless a custom license from Epic governs your use.
// Modified for Earth Online. See UPSTREAM.json for upstream files, changes and licence details.

// Adapted from SkinNaniteHierarchyAssemblyTransform and Orthogonalize,
// NaniteAssemblyTransform.ush at 3eff67728f3af055923319b71972e86b39cc77bd.
// Admission has checked a single full attachment per blade. The bone
// delta is uncompressed in Earth metres, the part is packed in cm.
fn pr_fig_skin(bone: mat4x3f, part: mat4x3f) -> mat4x3f {
    let rotation = mat3x3f(bone[0], bone[1], bone[2]);
    let x = rotation * part[0].xzy;
    var z = rotation * part[1].xzy;
    var y = rotation * part[2].xzy;
    z -= x * (dot(z, x) / dot(x, x));
    y -= x * (dot(y, x) / dot(x, x));
    y -= z * (dot(y, z) / dot(z, z));
    return mat4x3f(x, y, z, rotation * (part[3].xzy * 0.01) + bone[3]);
}
