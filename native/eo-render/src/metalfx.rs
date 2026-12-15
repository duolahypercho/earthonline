//! Native Apple MetalFX Temporal Scaler backend (`--metalfx` / `--no-metalfx`).
//!
//! Uses `wgpu-hal`'s Metal interop plus direct Objective-C runtime FFI into Apple's
//! `MetalFX.framework` (`MTLFXTemporalScaler`) with zero additional Cargo dependencies.
//! On non-Apple targets (`not(target_vendor = "apple")`), compiles as a zero-allocation
//! no-op stub whose `supports_device` returns `false` and whose `encode` methods write
//! an empty GPU timestamp span (when requested) and return `false`.
//!
//! Pipeline order when active:
//! 1. `metalfx-prep` fullscreen render pass (`metalfx_prep.wgsl`): converts Earth Online's
//!    `sky-velocity` (`cur_uv - prev_uv`, `2000 + reactive * 1000`, `VEL_NONE = 65000`) and
//!    reverse-Z `Depth32Float` into active-resolution pixel-space motion vectors (`Rg16Float`,
//!    `prev_px - cur_px`, `motionVectorScale = 1.0`) and reactive mask (`R8Unorm`).
//! 2. `MTLFXTemporalScaler::encodeToCommandBuffer:` directly on `wgpu-hal`'s raw Metal
//!    command buffer (with all prior Metal sub-encoders closed by the preceding wgpu pass),
//!    writing linear HDR upscaled/anti-aliased output directly into `out` (`Rgba16Float`).
//! 3. `metalfx-end` compute pass (when timed): records the end GPU timestamp query.

/// Runtime parameters for one MetalFX temporal scaling / native AA frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MetalFxParams {
    /// Active rendered input region `(w, h)` inside the allocated scene textures (varies with DRS).
    pub active_size: (u32, u32),
    /// Native target output resolution `(w, h)`.
    pub out_size: (u32, u32),
    /// Current frame sub-pixel camera projection jitter in NDC (`skyu.jitter.xy`).
    pub jitter_ndc: [f32; 2],
    /// Discard temporal history on frame 0 or camera cuts (`SkyGpu::is_reset_frame()`).
    pub reset: bool,
    /// Enable dynamic input content resolution (`inputContentWidth`/`inputContentHeight`).
    pub drs_enabled: bool,
    /// Minimum dynamic resolution scale factor (e.g. `0.50` -> up to `2.0x` upscale).
    pub drs_min_scale: f32,
}

impl Default for MetalFxParams {
    fn default() -> Self {
        Self {
            active_size: (1, 1),
            out_size: (1, 1),
            jitter_ndc: [0.0, 0.0],
            reset: true,
            drs_enabled: false,
            drs_min_scale: 0.5,
        }
    }
}

/// Complete WGSL source for `metalfx_prep.wgsl` composed after `look_common_source()`.
pub fn shader_source() -> String {
    format!("{}\n{}", crate::look::look_common_source(), crate::wgsl!("metalfx_prep.wgsl"))
}

/// Convert Earth Online's NDC projection jitter (`camera.rs:80`: clip offset `+jitter.xy * w`)
/// into MetalFX's framebuffer-pixel `jitterOffsetX` / `jitterOffsetY` (`+x` right, `+y` down).
#[inline]
pub fn jitter_offset_px(jitter_ndc: [f32; 2], active_size: (u32, u32)) -> [f32; 2] {
    let x = if jitter_ndc[0].is_finite() { jitter_ndc[0] * 0.5 * (active_size.0 as f32) } else { 0.0 };
    let y = if jitter_ndc[1].is_finite() { -jitter_ndc[1] * 0.5 * (active_size.1 as f32) } else { 0.0 };
    [x, y]
}

/// Compute MetalFX `(inputContentMinScale, inputContentMaxScale)` (`output / input`) from Earth
/// Online's `drs_min_scale` (`input / output`) and the GPU's supported scale range, adding 5%
/// headroom for even-pixel rounding so live DRS steps never trip MetalFX bounds validation.
#[inline]
pub fn drs_scale_bounds(drs_min_scale: f32, sup_min: f32, sup_max: f32) -> (f32, f32) {
    let lo_cap = if sup_min.is_finite() && sup_min > 0.0 { sup_min } else { 1.0 };
    let hi_cap = if sup_max.is_finite() && sup_max >= lo_cap { sup_max } else { 3.0_f32.max(lo_cap) };
    let min_scale = 1.0_f32.max(lo_cap).min(hi_cap);
    let floor_in = if drs_min_scale.is_finite() && drs_min_scale > 0.0 { drs_min_scale.clamp(0.33, 1.0) } else { 0.5 };
    let desired_max = (1.0 / floor_in) * 1.05;
    let max_scale = desired_max.clamp(min_scale, hi_cap);
    (min_scale, max_scale)
}

/// Clamp dynamic `inputContentWidth`/`inputContentHeight` cleanly inside both the allocated
/// input texture and the scaler's configured `[min_scale, max_scale]` ratio (`output / input`).
#[inline]
pub fn clamp_content_size(
    active: (u32, u32),
    alloc_in: (u32, u32),
    out: (u32, u32),
    min_scale: f32,
    max_scale: f32,
) -> (u32, u32) {
    let clamp_axis = |act: u32, alloc: u32, dst: u32| {
        let min_v = ((dst as f32) / max_scale.max(1.0)).ceil().max(1.0) as u32;
        let max_v = ((dst as f32) / min_scale.max(1.0)).floor().max(1.0) as u32;
        let lo = min_v.min(alloc).max(1);
        let hi = max_v.min(alloc).max(lo);
        act.clamp(lo, hi)
    };
    (clamp_axis(active.0, alloc_in.0, out.0), clamp_axis(active.1, alloc_in.1, out.1))
}

fn write_off_span(enc: &mut wgpu::CommandEncoder, ts: Option<(&wgpu::QuerySet, u32)>) {
    if ts.is_some() {
        let tw = ts.map(|(q, b)| wgpu::ComputePassTimestampWrites {
            query_set: q,
            beginning_of_pass_write_index: Some(b),
            end_of_pass_write_index: Some(b + 1),
        });
        enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("metalfx (off)"),
            timestamp_writes: tw,
        });
    }
}

// ============================================================================
// Apple Silicon / macOS native MetalFX implementation
// ============================================================================

#[cfg(target_vendor = "apple")]
mod imp {
    use super::{MetalFxParams, clamp_content_size, drs_scale_bounds, jitter_offset_px, shader_source, write_off_span};
    use bytemuck::{Pod, Zeroable};
    use std::collections::VecDeque;
    use std::ffi::{CStr, c_void};
    use std::ptr::null_mut;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Mutex, OnceLock};

    /// Maximum MetalFX command buffers allowed in flight concurrently on Apple Silicon.
    /// Keeps ANE inference queue depth at <= 3 (well below Apple Silicon's 128-slot ANE
    /// ring limit) while keeping GPU+ANE fully pipelined in windowed play and `--bench`.
    const MAX_IN_FLIGHT: usize = 3;

    // `MTLCommandBufferStatus` enum values (`MTLCommandBuffer.h`).
    const MTL_CMD_BUF_STATUS_COMMITTED: usize = 2;
    const MTL_CMD_BUF_STATUS_SCHEDULED: usize = 3;
    const MTL_CMD_BUF_STATUS_COMPLETED: usize = 4;
    const MTL_CMD_BUF_STATUS_ERROR: usize = 5;

    const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
    const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
    const MOTION_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;
    const REACTIVE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;

    // Verified Apple Metal `MTLPixelFormat` enum values (`MTLPixelFormat.h`).
    const MTL_PIXEL_FORMAT_R8_UNORM: usize = 10;
    const MTL_PIXEL_FORMAT_RG16_FLOAT: usize = 65;
    const MTL_PIXEL_FORMAT_RGBA16_FLOAT: usize = 115;
    const MTL_PIXEL_FORMAT_DEPTH32_FLOAT: usize = 252;

    #[link(name = "MetalFX", kind = "framework")]
    #[link(name = "objc")]
    unsafe extern "C" {
        fn objc_getClass(name: *const libc::c_char) -> *mut c_void;
        fn sel_registerName(name: *const libc::c_char) -> *mut c_void;
        // Never invoke directly — always transmute to exact non-variadic `extern "C" fn`.
        fn objc_msgSend();
        fn objc_autoreleasePoolPush() -> *mut c_void;
        fn objc_autoreleasePoolPop(pool: *mut c_void);
    }

    struct AutoreleasePool(*mut c_void);

    impl AutoreleasePool {
        #[inline]
        fn push() -> Self {
            Self(unsafe { objc_autoreleasePoolPush() })
        }
    }

    impl Drop for AutoreleasePool {
        #[inline]
        fn drop(&mut self) {
            unsafe { objc_autoreleasePoolPop(self.0) };
        }
    }

    struct Selectors {
        alloc: *mut c_void,
        init: *mut c_void,
        retain: *mut c_void,
        release: *mut c_void,
        responds_to_selector: *mut c_void,
        supports_device: *mut c_void,
        sup_min_scale: *mut c_void,
        sup_max_scale: *mut c_void,
        set_color_fmt: *mut c_void,
        set_depth_fmt: *mut c_void,
        set_motion_fmt: *mut c_void,
        set_output_fmt: *mut c_void,
        set_input_w: *mut c_void,
        set_input_h: *mut c_void,
        set_output_w: *mut c_void,
        set_output_h: *mut c_void,
        set_auto_exposure: *mut c_void,
        set_sync_init: *mut c_void,
        set_input_content_props: *mut c_void,
        set_input_content_min_scale: *mut c_void,
        set_input_content_max_scale: *mut c_void,
        set_reactive_enabled: *mut c_void,
        set_reactive_fmt: *mut c_void,
        set_jittered_mv: *mut c_void,
        new_temporal_scaler: *mut c_void,
        color_tex_usage: *mut c_void,
        depth_tex_usage: *mut c_void,
        motion_tex_usage: *mut c_void,
        reactive_tex_usage: *mut c_void,
        output_tex_usage: *mut c_void,
        tex_usage: *mut c_void,
        set_color_tex: *mut c_void,
        set_depth_tex: *mut c_void,
        set_motion_tex: *mut c_void,
        set_reactive_tex: *mut c_void,
        set_output_tex: *mut c_void,
        set_input_content_w: *mut c_void,
        set_input_content_h: *mut c_void,
        set_jitter_x: *mut c_void,
        set_jitter_y: *mut c_void,
        set_mv_scale_x: *mut c_void,
        set_mv_scale_y: *mut c_void,
        set_depth_reversed: *mut c_void,
        set_reset: *mut c_void,
        encode_to_cmd_buf: *mut c_void,
        enqueue: *mut c_void,
        status: *mut c_void,
        wait_until_completed: *mut c_void,
        error: *mut c_void,
        localized_description: *mut c_void,
        utf8_string: *mut c_void,
    }

    // SAFETY: Objective-C `SEL` pointers are process-wide immutable interned handles.
    unsafe impl Send for Selectors {}
    unsafe impl Sync for Selectors {}

    fn sel(name: &CStr) -> *mut c_void {
        unsafe { sel_registerName(name.as_ptr()) }
    }

    fn selectors() -> &'static Selectors {
        static SELS: OnceLock<Selectors> = OnceLock::new();
        SELS.get_or_init(|| Selectors {
            alloc: sel(c"alloc"),
            init: sel(c"init"),
            retain: sel(c"retain"),
            release: sel(c"release"),
            responds_to_selector: sel(c"respondsToSelector:"),
            supports_device: sel(c"supportsDevice:"),
            sup_min_scale: sel(c"supportedInputContentMinScaleForDevice:"),
            sup_max_scale: sel(c"supportedInputContentMaxScaleForDevice:"),
            set_color_fmt: sel(c"setColorTextureFormat:"),
            set_depth_fmt: sel(c"setDepthTextureFormat:"),
            set_motion_fmt: sel(c"setMotionTextureFormat:"),
            set_output_fmt: sel(c"setOutputTextureFormat:"),
            set_input_w: sel(c"setInputWidth:"),
            set_input_h: sel(c"setInputHeight:"),
            set_output_w: sel(c"setOutputWidth:"),
            set_output_h: sel(c"setOutputHeight:"),
            set_auto_exposure: sel(c"setAutoExposureEnabled:"),
            set_sync_init: sel(c"setRequiresSynchronousInitialization:"),
            set_input_content_props: sel(c"setInputContentPropertiesEnabled:"),
            set_input_content_min_scale: sel(c"setInputContentMinScale:"),
            set_input_content_max_scale: sel(c"setInputContentMaxScale:"),
            set_reactive_enabled: sel(c"setReactiveMaskTextureEnabled:"),
            set_reactive_fmt: sel(c"setReactiveMaskTextureFormat:"),
            set_jittered_mv: sel(c"setJitteredMotionVectorsEnabled:"),
            new_temporal_scaler: sel(c"newTemporalScalerWithDevice:"),
            color_tex_usage: sel(c"colorTextureUsage"),
            depth_tex_usage: sel(c"depthTextureUsage"),
            motion_tex_usage: sel(c"motionTextureUsage"),
            reactive_tex_usage: sel(c"reactiveMaskTextureUsage"),
            output_tex_usage: sel(c"outputTextureUsage"),
            tex_usage: sel(c"usage"),
            set_color_tex: sel(c"setColorTexture:"),
            set_depth_tex: sel(c"setDepthTexture:"),
            set_motion_tex: sel(c"setMotionTexture:"),
            set_reactive_tex: sel(c"setReactiveMaskTexture:"),
            set_output_tex: sel(c"setOutputTexture:"),
            set_input_content_w: sel(c"setInputContentWidth:"),
            set_input_content_h: sel(c"setInputContentHeight:"),
            set_jitter_x: sel(c"setJitterOffsetX:"),
            set_jitter_y: sel(c"setJitterOffsetY:"),
            set_mv_scale_x: sel(c"setMotionVectorScaleX:"),
            set_mv_scale_y: sel(c"setMotionVectorScaleY:"),
            set_depth_reversed: sel(c"setDepthReversed:"),
            set_reset: sel(c"setReset:"),
            encode_to_cmd_buf: sel(c"encodeToCommandBuffer:"),
            enqueue: sel(c"enqueue"),
            status: sel(c"status"),
            wait_until_completed: sel(c"waitUntilCompleted"),
            error: sel(c"error"),
            localized_description: sel(c"localizedDescription"),
            utf8_string: sel(c"UTF8String"),
        })
    }

    #[inline]
    unsafe fn msg_ptr(obj: *mut c_void, s: *mut c_void) -> *mut c_void {
        let f: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s) }
    }

    #[inline]
    unsafe fn msg_void(obj: *mut c_void, s: *mut c_void) {
        let f: unsafe extern "C" fn(*mut c_void, *mut c_void) =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s) }
    }

    #[inline]
    unsafe fn msg_ptr_ptr(obj: *mut c_void, s: *mut c_void, a: *mut c_void) -> *mut c_void {
        let f: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) -> *mut c_void =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s, a) }
    }

    #[inline]
    unsafe fn msg_void_ptr(obj: *mut c_void, s: *mut c_void, a: *mut c_void) {
        let f: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s, a) }
    }

    #[inline]
    unsafe fn msg_bool_ptr(obj: *mut c_void, s: *mut c_void, a: *mut c_void) -> bool {
        let f: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) -> i8 =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s, a) != 0 }
    }

    #[inline]
    unsafe fn msg_f32_ptr(obj: *mut c_void, s: *mut c_void, a: *mut c_void) -> f32 {
        let f: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) -> f32 =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s, a) }
    }

    #[inline]
    unsafe fn msg_void_usize(obj: *mut c_void, s: *mut c_void, a: usize) {
        let f: unsafe extern "C" fn(*mut c_void, *mut c_void, usize) =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s, a) }
    }

    #[inline]
    unsafe fn msg_void_bool(obj: *mut c_void, s: *mut c_void, a: bool) {
        let f: unsafe extern "C" fn(*mut c_void, *mut c_void, i8) =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s, if a { 1 } else { 0 }) }
    }

    #[inline]
    unsafe fn msg_void_f32(obj: *mut c_void, s: *mut c_void, a: f32) {
        let f: unsafe extern "C" fn(*mut c_void, *mut c_void, f32) =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s, a) }
    }

    #[inline]
    unsafe fn msg_usize(obj: *mut c_void, s: *mut c_void) -> usize {
        let f: unsafe extern "C" fn(*mut c_void, *mut c_void) -> usize =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s) }
    }

    #[inline]
    unsafe fn msg_cstr(obj: *mut c_void, s: *mut c_void) -> *const libc::c_char {
        let f: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *const libc::c_char =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s) }
    }

    /// Retained handle to a submitted `id<MTLCommandBuffer>` for bounded ANE queue pacing
    /// and GPU/ANE fault detection.
    struct RetainedCmdBuf(*mut c_void);

    // SAFETY: Exclusively accessed under `MetalFxPass::state` Mutex.
    unsafe impl Send for RetainedCmdBuf {}

    impl RetainedCmdBuf {
        unsafe fn retain(raw: *mut c_void) -> Self {
            let p = unsafe { msg_ptr(raw, selectors().retain) };
            Self(p)
        }

        fn status(&self) -> usize {
            if self.0.is_null() {
                MTL_CMD_BUF_STATUS_COMPLETED
            } else {
                unsafe { msg_usize(self.0, selectors().status) }
            }
        }

        /// Wait for this command buffer if it has already been committed; returns `Err(msg)`
        /// when Metal reported `MTLCommandBufferStatusError`.
        fn wait_and_check(&self) -> Result<(), String> {
            if self.0.is_null() {
                return Ok(());
            }
            let sels = selectors();
            unsafe {
                let mut st = msg_usize(self.0, sels.status);
                if st == MTL_CMD_BUF_STATUS_COMMITTED || st == MTL_CMD_BUF_STATUS_SCHEDULED {
                    msg_void(self.0, sels.wait_until_completed);
                    st = msg_usize(self.0, sels.status);
                }
                if st == MTL_CMD_BUF_STATUS_ERROR {
                    let _pool = AutoreleasePool::push();
                    let err = msg_ptr(self.0, sels.error);
                    let desc = if !err.is_null() {
                        let ns = msg_ptr(err, sels.localized_description);
                        let c = if !ns.is_null() { msg_cstr(ns, sels.utf8_string) } else { std::ptr::null() };
                        if !c.is_null() {
                            CStr::from_ptr(c).to_string_lossy().into_owned()
                        } else {
                            "unknown NSError".to_string()
                        }
                    } else {
                        "status == MTLCommandBufferStatusError".to_string()
                    };
                    return Err(desc);
                }
            }
            Ok(())
        }
    }

    impl Drop for RetainedCmdBuf {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { msg_void(self.0, selectors().release) };
                self.0 = null_mut();
            }
        }
    }

    #[inline]
    unsafe fn responds(obj: *mut c_void, s: *mut c_void) -> bool {
        !obj.is_null() && unsafe { msg_bool_ptr(obj, selectors().responds_to_selector, s) }
    }

    #[inline]
    fn descriptor_class() -> *mut c_void {
        unsafe { objc_getClass(c"MTLFXTemporalScalerDescriptor".as_ptr()) }
    }

    #[inline]
    fn raw_mtl_device(device: &wgpu::Device) -> Option<*mut c_void> {
        unsafe {
            device.as_hal::<wgpu::hal::api::Metal>().map(|hal_dev| {
                // `&**hal_dev.raw_device()` derefs `&Retained<ProtocolObject<dyn MTLDevice>>`
                // -> `&ProtocolObject<dyn MTLDevice>`, whose address is the ObjC `id<MTLDevice>`.
                &**hal_dev.raw_device() as *const _ as *mut c_void
            })
        }
    }

    #[inline]
    fn raw_mtl_texture(view: &wgpu::TextureView) -> Option<*mut c_void> {
        unsafe {
            view.texture().as_hal::<wgpu::hal::api::Metal>().map(|hal_tex| {
                // `raw_handle()` returns `&ProtocolObject<dyn MTLTexture>` == `id<MTLTexture>`.
                hal_tex.raw_handle() as *const _ as *mut c_void
            })
        }
    }

    /// Runtime probe: returns `true` iff this `wgpu::Device` is backed by a Metal device
    /// that supports `MTLFXTemporalScaler`.
    pub fn supports_device(device: &wgpu::Device) -> bool {
        let cls = descriptor_class();
        if cls.is_null() {
            return false;
        }
        let Some(raw_dev) = raw_mtl_device(device) else {
            return false;
        };
        let sels = selectors();
        unsafe {
            let _pool = AutoreleasePool::push();
            responds(cls, sels.supports_device) && msg_bool_ptr(cls, sels.supports_device, raw_dev)
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable, Default)]
    struct MetalFxPrepUniform {
        active_dims: [f32; 4],
        cfg: [u32; 4],
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct ScalerKey {
        alloc_in: (u32, u32),
        out: (u32, u32),
        drs_enabled: bool,
        drs_max_scale_milli: u32,
        want_reactive: bool,
    }

    struct NativeScaler {
        ptr: *mut c_void,
        reactive_enabled: bool,
        dynamic_enabled: bool,
        min_scale: f32,
        max_scale: f32,
        color_usage: usize,
        depth_usage: usize,
        motion_usage: usize,
        reactive_usage: usize,
        output_usage: usize,
    }

    // SAFETY: `NativeScaler` is exclusively accessed while holding `MetalFxPass::state` Mutex.
    unsafe impl Send for NativeScaler {}

    impl Drop for NativeScaler {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe { msg_void(self.ptr, selectors().release) };
                self.ptr = null_mut();
            }
        }
    }

    impl NativeScaler {
        fn new(device: &wgpu::Device, key: ScalerKey, drs_min_scale: f32) -> Option<Self> {
            let cls = descriptor_class();
            if cls.is_null() {
                return None;
            }
            let raw_dev = raw_mtl_device(device)?;
            let sels = selectors();

            unsafe {
                let _pool = AutoreleasePool::push();
                if !responds(cls, sels.supports_device) || !msg_bool_ptr(cls, sels.supports_device, raw_dev) {
                    return None;
                }

                let desc_alloc = msg_ptr(cls, sels.alloc);
                if desc_alloc.is_null() {
                    return None;
                }
                let desc = msg_ptr(desc_alloc, sels.init);
                if desc.is_null() {
                    return None;
                }

                // Ensure `desc` (+1 owned from alloc/init) is released on every exit path.
                struct ObjGuard(*mut c_void);
                impl Drop for ObjGuard {
                    fn drop(&mut self) {
                        if !self.0.is_null() {
                            unsafe { msg_void(self.0, selectors().release) };
                        }
                    }
                }
                let _desc_guard = ObjGuard(desc);

                msg_void_usize(desc, sels.set_color_fmt, MTL_PIXEL_FORMAT_RGBA16_FLOAT);
                msg_void_usize(desc, sels.set_depth_fmt, MTL_PIXEL_FORMAT_DEPTH32_FLOAT);
                msg_void_usize(desc, sels.set_motion_fmt, MTL_PIXEL_FORMAT_RG16_FLOAT);
                msg_void_usize(desc, sels.set_output_fmt, MTL_PIXEL_FORMAT_RGBA16_FLOAT);
                msg_void_usize(desc, sels.set_input_w, key.alloc_in.0 as usize);
                msg_void_usize(desc, sels.set_input_h, key.alloc_in.1 as usize);
                msg_void_usize(desc, sels.set_output_w, key.out.0 as usize);
                msg_void_usize(desc, sels.set_output_h, key.out.1 as usize);
                msg_void_bool(desc, sels.set_auto_exposure, true);
                // Compile the production ANE/GPU temporal upscaler synchronously up front so
                // frame 0 never races background MPSGraph compilation or skews `--bench` runs.
                if responds(desc, sels.set_sync_init) {
                    msg_void_bool(desc, sels.set_sync_init, true);
                }

                // Unjittered MVs from `sky-velocity` and `metalfx_prep.wgsl`.
                if responds(desc, sels.set_jittered_mv) {
                    msg_void_bool(desc, sels.set_jittered_mv, false);
                }

                let mut reactive_enabled = false;
                if key.want_reactive && responds(desc, sels.set_reactive_enabled) && responds(desc, sels.set_reactive_fmt) {
                    msg_void_bool(desc, sels.set_reactive_enabled, true);
                    msg_void_usize(desc, sels.set_reactive_fmt, MTL_PIXEL_FORMAT_R8_UNORM);
                    reactive_enabled = true;
                }

                let mut dynamic_enabled = false;
                let mut min_scale = 1.0_f32;
                let mut max_scale = 1.0_f32;
                if key.drs_enabled
                    && responds(desc, sels.set_input_content_props)
                    && responds(desc, sels.set_input_content_min_scale)
                    && responds(desc, sels.set_input_content_max_scale)
                {
                    let sup_min = if responds(cls, sels.sup_min_scale) {
                        msg_f32_ptr(cls, sels.sup_min_scale, raw_dev)
                    } else {
                        1.0
                    };
                    let sup_max = if responds(cls, sels.sup_max_scale) {
                        msg_f32_ptr(cls, sels.sup_max_scale, raw_dev)
                    } else {
                        3.0
                    };
                    let (lo, hi) = drs_scale_bounds(drs_min_scale, sup_min, sup_max);
                    msg_void_bool(desc, sels.set_input_content_props, true);
                    msg_void_f32(desc, sels.set_input_content_min_scale, lo);
                    msg_void_f32(desc, sels.set_input_content_max_scale, hi);
                    dynamic_enabled = true;
                    min_scale = lo;
                    max_scale = hi;
                }

                // `newTemporalScalerWithDevice:` returns a +1 owned ObjC object (or null).
                let scaler = msg_ptr_ptr(desc, sels.new_temporal_scaler, raw_dev);
                if scaler.is_null() {
                    return None;
                }

                // Confirm reactive setter exists on the runtime scaler instance too.
                if reactive_enabled && !responds(scaler, sels.set_reactive_tex) {
                    reactive_enabled = false;
                }

                let color_usage = if responds(scaler, sels.color_tex_usage) { msg_usize(scaler, sels.color_tex_usage) } else { 0 };
                let depth_usage = if responds(scaler, sels.depth_tex_usage) { msg_usize(scaler, sels.depth_tex_usage) } else { 0 };
                let motion_usage = if responds(scaler, sels.motion_tex_usage) { msg_usize(scaler, sels.motion_tex_usage) } else { 0 };
                let reactive_usage = if reactive_enabled && responds(scaler, sels.reactive_tex_usage) {
                    msg_usize(scaler, sels.reactive_tex_usage)
                } else {
                    0
                };
                let output_usage = if responds(scaler, sels.output_tex_usage) { msg_usize(scaler, sels.output_tex_usage) } else { 0 };

                Some(Self {
                    ptr: scaler,
                    reactive_enabled,
                    dynamic_enabled,
                    min_scale,
                    max_scale,
                    color_usage,
                    depth_usage,
                    motion_usage,
                    reactive_usage,
                    output_usage,
                })
            }
        }

        fn check_usages(
            &self,
            color: *mut c_void,
            depth: *mut c_void,
            motion: *mut c_void,
            reactive: Option<*mut c_void>,
            out: *mut c_void,
        ) -> bool {
            let sels = selectors();
            let ok = |tex: *mut c_void, req: usize, label: &str| -> bool {
                if req == 0 || tex.is_null() {
                    return true;
                }
                let got = unsafe { msg_usize(tex, sels.tex_usage) };
                if (got & req) != req {
                    eprintln!("metalfx: {label} MTLTextureUsage 0x{got:x} missing required bits 0x{req:x}");
                    false
                } else {
                    true
                }
            };
            ok(color, self.color_usage, "color")
                && ok(depth, self.depth_usage, "depth")
                && ok(motion, self.motion_usage, "motion")
                && ok(reactive.unwrap_or(null_mut()), self.reactive_usage, "reactive")
                && ok(out, self.output_usage, "output")
        }

        #[allow(clippy::too_many_arguments)]
        fn encode(
            &self,
            cmd_buf: *mut c_void,
            color: *mut c_void,
            depth: *mut c_void,
            motion: *mut c_void,
            reactive: Option<*mut c_void>,
            out: *mut c_void,
            content_size: (u32, u32),
            jitter_px: [f32; 2],
            reset: bool,
        ) {
            let sels = selectors();
            let s = self.ptr;
            unsafe {
                let _pool = AutoreleasePool::push();

                msg_void_ptr(s, sels.set_color_tex, color);
                msg_void_ptr(s, sels.set_depth_tex, depth);
                msg_void_ptr(s, sels.set_motion_tex, motion);
                if self.reactive_enabled {
                    msg_void_ptr(s, sels.set_reactive_tex, reactive.unwrap_or(null_mut()));
                }
                msg_void_ptr(s, sels.set_output_tex, out);

                msg_void_usize(s, sels.set_input_content_w, content_size.0 as usize);
                msg_void_usize(s, sels.set_input_content_h, content_size.1 as usize);
                msg_void_f32(s, sels.set_jitter_x, jitter_px[0]);
                msg_void_f32(s, sels.set_jitter_y, jitter_px[1]);
                msg_void_f32(s, sels.set_mv_scale_x, 1.0);
                msg_void_f32(s, sels.set_mv_scale_y, 1.0);
                msg_void_bool(s, sels.set_depth_reversed, true);
                msg_void_bool(s, sels.set_reset, reset);

                // Reserve `cmd_buf`'s FIFO slot on `MTLCommandQueue` BEFORE `encodeToCommandBuffer:`
                // so MetalFX's internal `MPSGraphExecutable::runAsyncWithMTLCommandQueue:` work is
                // always queued AFTER `cmd_buf` (preventing head-of-line `MTLSharedEvent` deadlock).
                msg_void(cmd_buf, sels.enqueue);

                msg_void_ptr(s, sels.encode_to_cmd_buf, cmd_buf);

                // Release MetalFX's strong property references immediately so textures can be
                // resized or dropped cleanly without being retained across frames.
                msg_void_ptr(s, sels.set_color_tex, null_mut());
                msg_void_ptr(s, sels.set_depth_tex, null_mut());
                msg_void_ptr(s, sels.set_motion_tex, null_mut());
                if self.reactive_enabled {
                    msg_void_ptr(s, sels.set_reactive_tex, null_mut());
                }
                msg_void_ptr(s, sels.set_output_tex, null_mut());
            }
        }
    }

    struct CachedPrepBind {
        depth: wgpu::Texture,
        vel: wgpu::Texture,
        look_buf: wgpu::Buffer,
        sky_buf: wgpu::Buffer,
        bg: wgpu::BindGroup,
    }

    struct PrepTargets {
        alloc_size: (u32, u32),
        motion: wgpu::TextureView,
        reactive: wgpu::TextureView,
        binds: Vec<CachedPrepBind>,
        bytes: u64,
    }

    struct OutCache {
        tex: wgpu::Texture,
        ts_begin_bg: Option<wgpu::BindGroup>,
        ts_end_bg: Option<wgpu::BindGroup>,
    }

    struct State {
        prep: Option<PrepTargets>,
        scaler: Option<(ScalerKey, NativeScaler)>,
        inited_out_size: (u32, u32),
        inited_outs: Vec<OutCache>,
        in_flight: VecDeque<RetainedCmdBuf>,
    }

    impl Drop for State {
        fn drop(&mut self) {
            // Drain every in-flight MetalFX command buffer before dropping `NativeScaler` so
            // ANE/MPSGraph never loses live scaler state mid-inference.
            while let Some(cb) = self.in_flight.pop_front() {
                let _ = cb.wait_and_check();
            }
        }
    }

    const TS_BEGIN_WGSL: &str = r#"
@group(0) @binding(0) var mfx_ts_out_wo: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(1, 1, 1)
fn mfx_ts_begin() {
    textureStore(mfx_ts_out_wo, vec2<i32>(0, 0), vec4<f32>(0.0));
}
"#;

    const TS_END_WGSL: &str = r#"
@group(0) @binding(0) var mfx_ts_out_ro: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> mfx_ts_sink: vec4<f32>;
@compute @workgroup_size(1, 1, 1)
fn mfx_ts_end() {
    mfx_ts_sink = textureLoad(mfx_ts_out_ro, vec2<i32>(0, 0), 0);
}
"#;

    /// Native Apple Silicon MetalFX Temporal Scaler pass (`Send + Sync`, zero steady-state
    /// allocations). Lazily allocates `metalfx-prep` targets on first `encode()` and caches the
    /// native `MTLFXTemporalScaler` across live DRS steps.
    pub struct MetalFxPass {
        device: wgpu::Device,
        supported: bool,
        uniform: wgpu::Buffer,
        ts_sink: wgpu::Buffer,
        prep_bgl: wgpu::BindGroupLayout,
        prep_pipe: wgpu::RenderPipeline,
        ts_begin_bgl: wgpu::BindGroupLayout,
        ts_begin_pipe: wgpu::ComputePipeline,
        ts_end_bgl: wgpu::BindGroupLayout,
        ts_end_pipe: wgpu::ComputePipeline,
        state: Mutex<State>,
        scaler_creations: AtomicU64,
        prep_allocations: AtomicU64,
        cmd_errors: AtomicU64,
    }

    fn tv(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(view) }
    }

    fn validate_tex_base(tex: &wgpu::Texture, format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> bool {
        tex.dimension() == wgpu::TextureDimension::D2
            && tex.sample_count() == 1
            && tex.depth_or_array_layers() == 1
            && tex.format() == format
            && tex.usage().contains(usage)
    }

    impl MetalFxPass {
        pub fn new(device: &wgpu::Device) -> Self {
            let fs = wgpu::ShaderStages::FRAGMENT;
            let e = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: fs, ty, count: None };
            let ubuf = wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            };
            let depth2 = wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            };
            let vel2 = wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            };
            let prep_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("metalfx-prep-bgl"),
                entries: &[e(0, ubuf), e(1, ubuf), e(2, ubuf), e(3, depth2), e(4, vel2)],
            });

            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("metalfx_prep.wgsl"),
                source: wgpu::ShaderSource::Wgsl(shader_source().into()),
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("metalfx-prep-pl"),
                bind_group_layouts: &[Some(&prep_bgl)],
                immediate_size: 0,
            });
            let prep_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("metalfx-prep"),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("mfx_prep_vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("mfx_prep_fs"),
                    compilation_options: Default::default(),
                    targets: &[
                        Some(wgpu::ColorTargetState {
                            format: MOTION_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: REACTIVE_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                    ],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });

            let cs = wgpu::ShaderStages::COMPUTE;
            let ts_begin_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("metalfx-ts-begin-bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: cs,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: HDR_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                }],
            });
            let ts_begin_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("metalfx-ts-begin.wgsl"),
                source: wgpu::ShaderSource::Wgsl(TS_BEGIN_WGSL.into()),
            });
            let ts_begin_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("metalfx-ts-begin-pl"),
                bind_group_layouts: &[Some(&ts_begin_bgl)],
                immediate_size: 0,
            });
            let ts_begin_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("metalfx-ts-begin"),
                layout: Some(&ts_begin_pl),
                module: &ts_begin_mod,
                entry_point: Some("mfx_ts_begin"),
                compilation_options: Default::default(),
                cache: None,
            });

            let ts_end_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("metalfx-ts-end-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: cs,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: cs,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
            let ts_end_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("metalfx-ts-end.wgsl"),
                source: wgpu::ShaderSource::Wgsl(TS_END_WGSL.into()),
            });
            let ts_end_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("metalfx-ts-end-pl"),
                bind_group_layouts: &[Some(&ts_end_bgl)],
                immediate_size: 0,
            });
            let ts_end_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("metalfx-ts-end"),
                layout: Some(&ts_end_pl),
                module: &ts_end_mod,
                entry_point: Some("mfx_ts_end"),
                compilation_options: Default::default(),
                cache: None,
            });

            let uniform = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("metalfx-prep-uniform"),
                size: std::mem::size_of::<MetalFxPrepUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let ts_sink = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("metalfx-ts-sink"),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });

            let supported = supports_device(device);
            Self {
                device: device.clone(),
                supported,
                uniform,
                ts_sink,
                prep_bgl,
                prep_pipe,
                ts_begin_bgl,
                ts_begin_pipe,
                ts_end_bgl,
                ts_end_pipe,
                state: Mutex::new(State {
                    prep: None,
                    scaler: None,
                    inited_out_size: (0, 0),
                    inited_outs: Vec::new(),
                    in_flight: VecDeque::with_capacity(MAX_IN_FLIGHT + 1),
                }),
                scaler_creations: AtomicU64::new(0),
                prep_allocations: AtomicU64::new(0),
                cmd_errors: AtomicU64::new(0),
            }
        }

        /// Bytes of wgpu-owned GPU resources (prep uniform + timestamp sink + lazily allocated prep targets).
        /// MetalFX's internal temporal history textures are owned privately by MetalFX.framework.
        pub fn bytes(&self) -> u64 {
            let prep_bytes = self.state.lock().unwrap().prep.as_ref().map_or(0, |p| p.bytes);
            prep_bytes + self.uniform.size() + self.ts_sink.size()
        }

        /// Number of `MTLFXTemporalScaler` instances created over this pass's lifetime.
        pub fn scaler_creations(&self) -> u64 {
            self.scaler_creations.load(Ordering::Relaxed)
        }

        /// Number of `metalfx-prep` target allocations over this pass's lifetime.
        pub fn prep_allocations(&self) -> u64 {
            self.prep_allocations.load(Ordering::Relaxed)
        }

        /// Number of Metal command buffer errors observed on MetalFX submissions (`0` in healthy runs).
        pub fn cmd_errors(&self) -> u64 {
            self.cmd_errors.load(Ordering::Relaxed)
        }

        /// Drain completed MetalFX command buffers and bound in-flight ANE depth to `< max_keep`.
        /// Returns `false` if a Metal/ANE command buffer fault was observed.
        fn pace_in_flight(&self, state: &mut State, max_keep: usize) -> bool {
            // Reap already-completed buffers without blocking.
            while let Some(front) = state.in_flight.front() {
                let st = front.status();
                if st == MTL_CMD_BUF_STATUS_COMPLETED || st == MTL_CMD_BUF_STATUS_ERROR {
                    let cb = state.in_flight.pop_front().unwrap();
                    if let Err(msg) = cb.wait_and_check() {
                        let prev = self.cmd_errors.fetch_add(1, Ordering::Relaxed);
                        if prev < 3 {
                            eprintln!("metalfx: Metal command buffer failed: {msg}");
                        }
                    }
                } else {
                    break;
                }
            }
            // Apply bounded backpressure so unpaced `--shots`/`--bench` bursts never overflow
            // Apple Silicon's 128-slot ANE inference ring.
            while state.in_flight.len() > max_keep {
                let cb = state.in_flight.pop_front().unwrap();
                if let Err(msg) = cb.wait_and_check() {
                    let prev = self.cmd_errors.fetch_add(1, Ordering::Relaxed);
                    if prev < 3 {
                        eprintln!("metalfx: Metal command buffer failed: {msg}");
                    }
                }
            }
            self.cmd_errors.load(Ordering::Relaxed) == 0
        }

        fn ensure_prep(&self, state: &mut State, alloc_size: (u32, u32)) {
            if state.prep.as_ref().is_some_and(|p| p.alloc_size == alloc_size) {
                return;
            }
            let make = |label: &str, format: wgpu::TextureFormat| {
                self.device
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some(label),
                        size: wgpu::Extent3d { width: alloc_size.0, height: alloc_size.1, depth_or_array_layers: 1 },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    })
                    .create_view(&Default::default())
            };
            let motion = make("metalfx-motion", MOTION_FORMAT);
            let reactive = make("metalfx-reactive", REACTIVE_FORMAT);
            let px = alloc_size.0 as u64 * alloc_size.1 as u64;
            // Rg16Float (4 B/px) + R8Unorm (1 B/px).
            let bytes = px * 5;
            state.prep = Some(PrepTargets { alloc_size, motion, reactive, binds: Vec::new(), bytes });
            self.prep_allocations.fetch_add(1, Ordering::Relaxed);
        }

        fn ensure_scaler(&self, state: &mut State, key: ScalerKey, drs_min_scale: f32) -> Option<bool> {
            if state.scaler.as_ref().is_some_and(|(k, _)| *k == key) {
                return Some(false);
            }
            // Drain all in-flight ANE inferences before destroying the previous scaler instance.
            let _ = self.pace_in_flight(state, 0);
            state.scaler = None;
            let scaler = NativeScaler::new(&self.device, key, drs_min_scale)?;
            state.scaler = Some((key, scaler));
            self.scaler_creations.fetch_add(1, Ordering::Relaxed);
            Some(true)
        }

        fn check_init_out(state: &mut State, out: &wgpu::TextureView, out_size: (u32, u32)) -> (bool, usize) {
            if state.inited_out_size != out_size {
                state.inited_outs.clear();
                state.inited_out_size = out_size;
            }
            let tex = out.texture();
            if let Some(idx) = state.inited_outs.iter().position(|c| c.tex == *tex) {
                (false, idx)
            } else {
                if state.inited_outs.len() >= 4 {
                    state.inited_outs.remove(0);
                }
                state.inited_outs.push(OutCache { tex: tex.clone(), ts_begin_bg: None, ts_end_bg: None });
                (true, state.inited_outs.len() - 1)
            }
        }

        fn maybe_init_out(
            enc: &mut wgpu::CommandEncoder,
            out: &wgpu::TextureView,
            need_init: bool,
            ts: Option<(&wgpu::QuerySet, u32)>,
        ) {
            if !need_init {
                return;
            }
            // Mark `out` as implicitly initialized in `wgpu-core`'s `TextureInitTracker` on its
            // first use so subsequent wgpu reads/copies in another CommandEncoder never zero-clear
            // MetalFX's rendered output. Runs once per texture lifetime (0 ms in steady state).
            let init_tw = ts.map(|(q, b)| wgpu::RenderPassTimestampWrites {
                query_set: q,
                beginning_of_pass_write_index: Some(b),
                end_of_pass_write_index: None,
            });
            let _pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("metalfx-init-out"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: out,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: init_tw,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }

        fn write_end_ts(
            &self,
            state: &mut State,
            out_idx: usize,
            out: &wgpu::TextureView,
            enc: &mut wgpu::CommandEncoder,
            ts: Option<(&wgpu::QuerySet, u32)>,
        ) {
            if ts.is_some() {
                let bg = state.inited_outs[out_idx].ts_end_bg.get_or_insert_with(|| {
                    self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("metalfx-ts-end-bg"),
                        layout: &self.ts_end_bgl,
                        entries: &[
                            tv(0, out),
                            wgpu::BindGroupEntry { binding: 1, resource: self.ts_sink.as_entire_binding() },
                        ],
                    })
                });
                let end_tw = ts.map(|(q, b)| wgpu::ComputePassTimestampWrites {
                    query_set: q,
                    beginning_of_pass_write_index: None,
                    end_of_pass_write_index: Some(b + 1),
                });
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("metalfx-end"),
                    timestamp_writes: end_tw,
                });
                // Read 1 texel of `out` so Metal's tracked RAW hazard barrier orders this timestamp
                // strictly AFTER `MTLFXTemporalScaler` finishes writing `out` on Apple Silicon.
                pass.set_pipeline(&self.ts_end_pipe);
                pass.set_bind_group(0, &*bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
        }

        fn common_validate(
            color: &wgpu::TextureView,
            depth: &wgpu::TextureView,
            out: &wgpu::TextureView,
            params: MetalFxParams,
        ) -> Option<((u32, u32), (u32, u32), (u32, u32))> {
            let ct = color.texture();
            let dt = depth.texture();
            let ot = out.texture();
            let alloc_in = (ct.width(), ct.height());
            let active = params.active_size;
            let out_size = params.out_size;

            if active.0 == 0 || active.1 == 0 || out_size.0 == 0 || out_size.1 == 0 {
                return None;
            }
            if active.0 > alloc_in.0 || active.1 > alloc_in.1 {
                return None;
            }
            // MetalFX Temporal Scaler strictly requires input <= output (no SSAA downscaling).
            if alloc_in.0 > out_size.0 || alloc_in.1 > out_size.1 {
                return None;
            }
            if dt.width() != alloc_in.0 || dt.height() != alloc_in.1 {
                return None;
            }
            if ot.width() != out_size.0 || ot.height() != out_size.1 {
                return None;
            }
            let read_u = wgpu::TextureUsages::TEXTURE_BINDING;
            let out_u = wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT;
            if !validate_tex_base(ct, HDR_FORMAT, read_u)
                || !validate_tex_base(dt, DEPTH_FORMAT, read_u)
                || !validate_tex_base(ot, HDR_FORMAT, out_u)
            {
                return None;
            }
            Some((alloc_in, active, out_size))
        }

        fn make_key(alloc_in: (u32, u32), active: (u32, u32), out_size: (u32, u32), params: MetalFxParams, want_reactive: bool) -> ScalerKey {
            let drs_enabled = params.drs_enabled || active != alloc_in;
            let drs_max_scale_milli = if drs_enabled {
                let (_, hi) = drs_scale_bounds(params.drs_min_scale, 1.0, 3.0);
                (hi * 1000.0).round() as u32
            } else {
                1000
            };
            ScalerKey { alloc_in, out: out_size, drs_enabled, drs_max_scale_milli, want_reactive }
        }

        /// Full MetalFX pass: runs `metalfx-prep` (converting Earth Online `sky-velocity` +
        /// reverse-Z `depth` into pixel-space motion vectors & reactive mask), finishes the
        /// preceding wgpu commands, encodes `MTLFXTemporalScaler` on a dedicated raw Metal
        /// command encoder (`wgpu 30` forbids mixing `EncodingApi::Wgpu` and `EncodingApi::Raw`
        /// on one `CommandEncoder`), submits `[pre_cb, mfx_cb]` in order, and replaces `*enc`
        /// with a fresh post-MetalFX encoder carrying the end timestamp write.
        ///
        /// Returns `true` if MetalFX encoded into `out`, or `false` on unsupported hardware,
        /// SSAA (`input > output`), or invalid inputs (emitting an empty timestamp span on `ts`).
        #[allow(clippy::too_many_arguments)]
        pub fn encode(
            &self,
            enc: &mut wgpu::CommandEncoder,
            queue: &wgpu::Queue,
            color: &wgpu::TextureView,
            depth: &wgpu::TextureView,
            vel: &wgpu::TextureView,
            out: &wgpu::TextureView,
            look_buf: &wgpu::Buffer,
            sky_buf: &wgpu::Buffer,
            params: MetalFxParams,
            ts: Option<(&wgpu::QuerySet, u32)>,
        ) -> bool {
            self.encode_inner(enc, queue, color, depth, vel, out, look_buf, sky_buf, params, ts, None)
        }

        /// Deferred-submission variant of [`Self::encode`] for frame-level command-buffer
        /// batching (`--split-finish`): flushes any prior command buffers in `out_cbs` together
        /// with `pre_cb` BEFORE invoking `MTLFXTemporalScaler::encodeToCommandBuffer:`, then
        /// submits `mfx_cb` immediately so MetalFX's internal ANE/MPSGraph command buffer never
        /// jumps ahead of `pre_cb` or `mfx_cb` in Metal's FIFO queue. Leaves `out_cbs` empty and
        /// replaces `*enc` with a fresh post-MetalFX encoder.
        #[allow(clippy::too_many_arguments)]
        pub fn encode_buffered(
            &self,
            enc: &mut wgpu::CommandEncoder,
            queue: &wgpu::Queue,
            color: &wgpu::TextureView,
            depth: &wgpu::TextureView,
            vel: &wgpu::TextureView,
            out: &wgpu::TextureView,
            look_buf: &wgpu::Buffer,
            sky_buf: &wgpu::Buffer,
            params: MetalFxParams,
            ts: Option<(&wgpu::QuerySet, u32)>,
            out_cbs: &mut Vec<wgpu::CommandBuffer>,
        ) -> bool {
            self.encode_inner(enc, queue, color, depth, vel, out, look_buf, sky_buf, params, ts, Some(out_cbs))
        }

        #[allow(clippy::too_many_arguments)]
        fn encode_inner(
            &self,
            enc: &mut wgpu::CommandEncoder,
            queue: &wgpu::Queue,
            color: &wgpu::TextureView,
            depth: &wgpu::TextureView,
            vel: &wgpu::TextureView,
            out: &wgpu::TextureView,
            look_buf: &wgpu::Buffer,
            sky_buf: &wgpu::Buffer,
            params: MetalFxParams,
            ts: Option<(&wgpu::QuerySet, u32)>,
            mut out_cbs: Option<&mut Vec<wgpu::CommandBuffer>>,
        ) -> bool {
            if !self.supported || self.cmd_errors.load(Ordering::Relaxed) > 0 {
                write_off_span(enc, ts);
                return false;
            }
            let Some((alloc_in, active, out_size)) = Self::common_validate(color, depth, out, params) else {
                write_off_span(enc, ts);
                return false;
            };
            let vt = vel.texture();
            if vt.dimension() != wgpu::TextureDimension::D2
                || vt.sample_count() != 1
                || vt.depth_or_array_layers() != 1
                || vt.width() < active.0
                || vt.height() < active.1
                || !vt.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)
            {
                write_off_span(enc, ts);
                return false;
            }

            let Some(raw_color) = raw_mtl_texture(color) else {
                write_off_span(enc, ts);
                return false;
            };
            let Some(raw_depth) = raw_mtl_texture(depth) else {
                write_off_span(enc, ts);
                return false;
            };
            let Some(raw_out) = raw_mtl_texture(out) else {
                write_off_span(enc, ts);
                return false;
            };

            let key = Self::make_key(alloc_in, active, out_size, params, true);
            let mut state = self.state.lock().unwrap();
            if !self.pace_in_flight(&mut state, MAX_IN_FLIGHT.saturating_sub(1)) {
                write_off_span(enc, ts);
                return false;
            }
            let Some(scaler_just_created) = self.ensure_scaler(&mut state, key, params.drs_min_scale) else {
                write_off_span(enc, ts);
                return false;
            };
            self.ensure_prep(&mut state, alloc_in);

            let (dynamic_enabled, min_scale, max_scale, reactive_enabled) = {
                let s = &state.scaler.as_ref().unwrap().1;
                (s.dynamic_enabled, s.min_scale, s.max_scale, s.reactive_enabled)
            };
            let content_size = if dynamic_enabled {
                clamp_content_size(active, alloc_in, out_size, min_scale, max_scale)
            } else {
                alloc_in
            };
            let effective_reset = params.reset || scaler_just_created;

            let u = MetalFxPrepUniform {
                active_dims: [
                    content_size.0 as f32,
                    content_size.1 as f32,
                    1.0 / (content_size.0 as f32),
                    1.0 / (content_size.1 as f32),
                ],
                cfg: [if effective_reset { 1 } else { 0 }, if reactive_enabled { 1 } else { 0 }, alloc_in.0, alloc_in.1],
            };
            queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));

            let raw_motion = raw_mtl_texture(&state.prep.as_ref().unwrap().motion);
            let raw_reactive = if reactive_enabled {
                raw_mtl_texture(&state.prep.as_ref().unwrap().reactive)
            } else {
                None
            };
            let Some(raw_motion) = raw_motion else {
                write_off_span(enc, ts);
                return false;
            };
            if !state.scaler.as_ref().unwrap().1.check_usages(raw_color, raw_depth, raw_motion, raw_reactive, raw_out) {
                write_off_span(enc, ts);
                return false;
            }

            let (need_init_out, out_idx) = Self::check_init_out(&mut state, out, out_size);
            Self::maybe_init_out(enc, out, need_init_out, ts);

            // Cache the `metalfx-prep` bind group across frames (zero allocations in steady state).
            let prep = state.prep.as_mut().unwrap();
            let bg_idx = prep
                .binds
                .iter()
                .position(|b| {
                    b.depth == *depth.texture()
                        && b.vel == *vel.texture()
                        && b.look_buf == *look_buf
                        && b.sky_buf == *sky_buf
                })
                .unwrap_or_else(|| {
                    if prep.binds.len() >= 4 {
                        prep.binds.clear();
                    }
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("metalfx-prep-bg"),
                        layout: &self.prep_bgl,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: look_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: sky_buf.as_entire_binding() },
                            tv(3, depth),
                            tv(4, vel),
                        ],
                    });
                    prep.binds.push(CachedPrepBind {
                        depth: depth.texture().clone(),
                        vel: vel.texture().clone(),
                        look_buf: look_buf.clone(),
                        sky_buf: sky_buf.clone(),
                        bg,
                    });
                    prep.binds.len() - 1
                });

            // Fullscreen RenderPass (`metalfx-prep`) writes pixel-space MVs + reactive mask for
            // `0..content_w x 0..content_h`.
            {
                let prep_tw = (!need_init_out).then_some(()).and(ts).map(|(q, b)| wgpu::RenderPassTimestampWrites {
                    query_set: q,
                    beginning_of_pass_write_index: Some(b),
                    end_of_pass_write_index: None,
                });
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("metalfx-prep"),
                    color_attachments: &[
                        Some(wgpu::RenderPassColorAttachment {
                            view: &prep.motion,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: &prep.reactive,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                        }),
                    ],
                    depth_stencil_attachment: None,
                    timestamp_writes: prep_tw,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.prep_pipe);
                pass.set_bind_group(0, &prep.binds[bg_idx].bg, &[]);
                pass.set_viewport(0.0, 0.0, content_size.0 as f32, content_size.1 as f32, 0.0, 1.0);
                pass.set_scissor_rect(0, 0, content_size.0, content_size.1);
                pass.draw(0..3, 0..1);
            }

            let jitter_px = jitter_offset_px(params.jitter_ndc, content_size);

            // `wgpu 30` enforces one `EncodingApi` (`Wgpu` vs `Raw`) per `CommandEncoder`.
            // Finish and submit ALL pre-MetalFX work (`PendingWrites`, any prior `--split-finish`
            // buffers in `out_cbs`, and `pre_cb` containing `metalfx-prep`) onto Metal's queue
            // BEFORE calling `MTLFXTemporalScaler::encodeToCommandBuffer:`. Apple's MetalFX
            // runtime synchronously commits an internal ANE/MPSGraph command buffer onto
            // `cmd_buf.commandQueue` inside `encodeToCommandBuffer:`; deferring `pre_cb` or
            // `mfx_cb` behind it would cause head-of-line `MTLSharedEvent` deadlock.
            let pre_enc = std::mem::replace(
                enc,
                self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("post-metalfx") }),
            );
            let pre_cb = pre_enc.finish();
            if let Some(cbs) = out_cbs.as_deref_mut() {
                cbs.push(pre_cb);
                queue.submit(cbs.drain(..));
            } else {
                queue.submit([pre_cb]);
            }

            let mut mfx_enc =
                self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("metalfx-raw") });
            let retained_cb = {
                let scaler = &state.scaler.as_ref().unwrap().1;
                unsafe {
                    mfx_enc.as_hal_mut::<wgpu::hal::api::Metal, _, _>(|hal_enc| {
                        let cmd_buf = hal_enc.and_then(|e| e.raw_command_buffer()).map(|cb| cb as *const _ as *mut c_void)?;
                        scaler.encode(
                            cmd_buf,
                            raw_color,
                            raw_depth,
                            raw_motion,
                            raw_reactive,
                            raw_out,
                            content_size,
                            jitter_px,
                            effective_reset,
                        );
                        Some(RetainedCmdBuf::retain(cmd_buf))
                    })
                }
            };
            let mfx_cb = mfx_enc.finish();
            let encoded = if let Some(rcb) = retained_cb {
                queue.submit([mfx_cb]);
                state.in_flight.push_back(rcb);
                true
            } else {
                false
            };

            self.write_end_ts(&mut state, out_idx, out, enc, ts);
            encoded
        }

        /// Direct MetalFX helper accepting caller-supplied pixel-space `motion` (`Rg16Float`,
        /// `prev_px - cur_px` with `motionVectorScale = 1.0`) and optional `reactive` (`R8Unorm`).
        /// Used by isolated live GPU sign/jitter/DRS verification tests.
        #[allow(clippy::too_many_arguments)]
        pub fn encode_raw(
            &self,
            enc: &mut wgpu::CommandEncoder,
            queue: &wgpu::Queue,
            color: &wgpu::TextureView,
            depth: &wgpu::TextureView,
            motion: &wgpu::TextureView,
            reactive: Option<&wgpu::TextureView>,
            out: &wgpu::TextureView,
            params: MetalFxParams,
            ts: Option<(&wgpu::QuerySet, u32)>,
        ) -> bool {
            if !self.supported || self.cmd_errors.load(Ordering::Relaxed) > 0 {
                write_off_span(enc, ts);
                return false;
            }
            let Some((alloc_in, active, out_size)) = Self::common_validate(color, depth, out, params) else {
                write_off_span(enc, ts);
                return false;
            };
            let read_u = wgpu::TextureUsages::TEXTURE_BINDING;
            let mt = motion.texture();
            if mt.width() != alloc_in.0 || mt.height() != alloc_in.1 || !validate_tex_base(mt, MOTION_FORMAT, read_u) {
                write_off_span(enc, ts);
                return false;
            }
            if let Some(rv) = reactive {
                let rt = rv.texture();
                if rt.width() != alloc_in.0 || rt.height() != alloc_in.1 || !validate_tex_base(rt, REACTIVE_FORMAT, read_u) {
                    write_off_span(enc, ts);
                    return false;
                }
            }

            let Some(raw_color) = raw_mtl_texture(color) else {
                write_off_span(enc, ts);
                return false;
            };
            let Some(raw_depth) = raw_mtl_texture(depth) else {
                write_off_span(enc, ts);
                return false;
            };
            let Some(raw_motion) = raw_mtl_texture(motion) else {
                write_off_span(enc, ts);
                return false;
            };
            let raw_reactive = match reactive {
                Some(rv) => match raw_mtl_texture(rv) {
                    Some(p) => Some(p),
                    None => {
                        write_off_span(enc, ts);
                        return false;
                    }
                },
                None => None,
            };
            let Some(raw_out) = raw_mtl_texture(out) else {
                write_off_span(enc, ts);
                return false;
            };

            let key = Self::make_key(alloc_in, active, out_size, params, reactive.is_some());
            let mut state = self.state.lock().unwrap();
            if !self.pace_in_flight(&mut state, MAX_IN_FLIGHT.saturating_sub(1)) {
                write_off_span(enc, ts);
                return false;
            }
            let Some(scaler_just_created) = self.ensure_scaler(&mut state, key, params.drs_min_scale) else {
                write_off_span(enc, ts);
                return false;
            };
            if !state.scaler.as_ref().unwrap().1.check_usages(raw_color, raw_depth, raw_motion, raw_reactive, raw_out) {
                write_off_span(enc, ts);
                return false;
            }

            let (need_init_out, out_idx) = Self::check_init_out(&mut state, out, out_size);
            Self::maybe_init_out(enc, out, need_init_out, ts);

            if !need_init_out && ts.is_some() {
                let bg = state.inited_outs[out_idx].ts_begin_bg.get_or_insert_with(|| {
                    self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("metalfx-ts-begin-bg"),
                        layout: &self.ts_begin_bgl,
                        entries: &[tv(0, out)],
                    })
                });
                let begin_tw = ts.map(|(q, b)| wgpu::ComputePassTimestampWrites {
                    query_set: q,
                    beginning_of_pass_write_index: Some(b),
                    end_of_pass_write_index: None,
                });
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("metalfx-raw-begin"),
                    timestamp_writes: begin_tw,
                });
                // Touch 1 texel of `out` so Metal's WAW hazard barrier orders `MTLFXTemporalScaler`
                // strictly AFTER this start timestamp on Apple Silicon.
                pass.set_pipeline(&self.ts_begin_pipe);
                pass.set_bind_group(0, &*bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }

            let (dynamic_enabled, min_scale, max_scale, reactive_enabled) = {
                let s = &state.scaler.as_ref().unwrap().1;
                (s.dynamic_enabled, s.min_scale, s.max_scale, s.reactive_enabled)
            };
            let content_size = if dynamic_enabled {
                clamp_content_size(active, alloc_in, out_size, min_scale, max_scale)
            } else {
                alloc_in
            };
            let effective_reset = params.reset || scaler_just_created;
            let jitter_px = jitter_offset_px(params.jitter_ndc, content_size);

            let pre_enc = std::mem::replace(
                enc,
                self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("post-metalfx-raw") }),
            );
            let pre_cb = pre_enc.finish();
            queue.submit([pre_cb]);

            let mut mfx_enc =
                self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("metalfx-raw") });
            let retained_cb = {
                let scaler = &state.scaler.as_ref().unwrap().1;
                unsafe {
                    mfx_enc.as_hal_mut::<wgpu::hal::api::Metal, _, _>(|hal_enc| {
                        let cmd_buf = hal_enc.and_then(|e| e.raw_command_buffer()).map(|cb| cb as *const _ as *mut c_void)?;
                        scaler.encode(
                            cmd_buf,
                            raw_color,
                            raw_depth,
                            raw_motion,
                            if reactive_enabled { raw_reactive } else { None },
                            raw_out,
                            content_size,
                            jitter_px,
                            effective_reset,
                        );
                        Some(RetainedCmdBuf::retain(cmd_buf))
                    })
                }
            };
            let mfx_cb = mfx_enc.finish();

            let encoded = if let Some(rcb) = retained_cb {
                queue.submit([mfx_cb]);
                state.in_flight.push_back(rcb);
                true
            } else {
                false
            };

            self.write_end_ts(&mut state, out_idx, out, enc, ts);
            encoded
        }
    }
}

// ============================================================================
// Portable non-Apple no-op stub (Linux / Windows)
// ============================================================================

#[cfg(not(target_vendor = "apple"))]
mod imp {
    use super::{MetalFxParams, write_off_span};

    /// Runtime probe: MetalFX is available only on supported Apple platforms.
    pub fn supports_device(_device: &wgpu::Device) -> bool {
        false
    }

    /// Cross-platform no-op stub for non-Apple targets (zero GPU allocations).
    pub struct MetalFxPass;

    impl MetalFxPass {
        pub fn new(_device: &wgpu::Device) -> Self {
            Self
        }

        pub fn bytes(&self) -> u64 {
            0
        }

        pub fn scaler_creations(&self) -> u64 {
            0
        }

        pub fn prep_allocations(&self) -> u64 {
            0
        }

        pub fn cmd_errors(&self) -> u64 {
            0
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode(
            &self,
            enc: &mut wgpu::CommandEncoder,
            _queue: &wgpu::Queue,
            _color: &wgpu::TextureView,
            _depth: &wgpu::TextureView,
            _vel: &wgpu::TextureView,
            _out: &wgpu::TextureView,
            _look_buf: &wgpu::Buffer,
            _sky_buf: &wgpu::Buffer,
            _params: MetalFxParams,
            ts: Option<(&wgpu::QuerySet, u32)>,
        ) -> bool {
            write_off_span(enc, ts);
            false
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_buffered(
            &self,
            enc: &mut wgpu::CommandEncoder,
            _queue: &wgpu::Queue,
            _color: &wgpu::TextureView,
            _depth: &wgpu::TextureView,
            _vel: &wgpu::TextureView,
            _out: &wgpu::TextureView,
            _look_buf: &wgpu::Buffer,
            _sky_buf: &wgpu::Buffer,
            _params: MetalFxParams,
            ts: Option<(&wgpu::QuerySet, u32)>,
            _out_cbs: &mut Vec<wgpu::CommandBuffer>,
        ) -> bool {
            write_off_span(enc, ts);
            false
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_raw(
            &self,
            enc: &mut wgpu::CommandEncoder,
            _queue: &wgpu::Queue,
            _color: &wgpu::TextureView,
            _depth: &wgpu::TextureView,
            _motion: &wgpu::TextureView,
            _reactive: Option<&wgpu::TextureView>,
            _out: &wgpu::TextureView,
            _params: MetalFxParams,
            ts: Option<(&wgpu::QuerySet, u32)>,
        ) -> bool {
            write_off_span(enc, ts);
            false
        }
    }
}

pub use imp::{MetalFxPass, supports_device};

// Compile-time guarantee that `MetalFxPass` is `Send + Sync` on every target platform.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<MetalFxPass>();
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jitter_offset_sign_matches_camera_projection() {
        let j = jitter_offset_px([2.0 / 1280.0 * 0.5, 2.0 / 720.0 * 0.25], (1280, 720));
        assert!((j[0] - 0.5).abs() < 1e-6, "expected +0.5 px, got {}", j[0]);
        assert!((j[1] + 0.25).abs() < 1e-6, "expected -0.25 px, got {}", j[1]);

        let nan_j = jitter_offset_px([f32::NAN, f32::INFINITY], (1920, 1080));
        assert_eq!(nan_j, [0.0, 0.0]);
    }

    #[test]
    fn drs_scale_bounds_and_content_clamp_cover_even_rounding() {
        let (lo, hi) = drs_scale_bounds(0.50, 1.0, 3.0);
        assert!((lo - 1.0).abs() < 1e-6);
        assert!(hi >= 2.05 && hi <= 3.0, "expected ~2.10 headroom, got {hi}");

        // 1920x1080 at 50% DRS with even-pixel rounding (958x538 -> scale 2.004) stays unclamped.
        let c = clamp_content_size((958, 538), (1920, 1080), (1920, 1080), lo, hi);
        assert_eq!(c, (958, 538));

        // Out-of-range active request clamps cleanly to `[ceil(out / hi), alloc_in]`.
        let clamped_lo = clamp_content_size((300, 150), (1920, 1080), (1920, 1080), lo, hi);
        assert!(1920.0 / clamped_lo.0 as f32 <= hi + 1e-4);
        assert!(1080.0 / clamped_lo.1 as f32 <= hi + 1e-4);
    }

    #[test]
    fn prep_shader_validates_in_naga() {
        let src = shader_source();
        let m = wgpu::naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("metalfx_prep.wgsl parse error: {}", e.emit_to_string(&src)));
        let info = wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&m)
        .unwrap_or_else(|e| panic!("metalfx_prep.wgsl validate error: {}", e.emit_to_string(&src)));
        #[cfg(target_os = "macos")]
        {
            let mut opts = wgpu::naga::back::msl::Options::default();
            opts.lang_version = (2, 3);
            let _ = wgpu::naga::back::msl::write_string(&m, &info, &opts, &wgpu::naga::back::msl::PipelineOptions::default())
                .unwrap_or_else(|e| panic!("metalfx_prep.wgsl MSL error: {e:?}"));
        }
        #[cfg(not(target_os = "macos"))]
        let _ = info;
    }
}
