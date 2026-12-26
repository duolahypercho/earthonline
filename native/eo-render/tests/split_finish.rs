//! (`--split-finish`, opt-in) A frame cut into parts that worker threads finish
//! (split_finish.rs) runs its commands in their order: each part copies what
//! the part before it wrote, so a part run early would pass on zeros. The
//! frame's last encoder, finished in place, comes last. Parts a frame armed
//! and never took are dropped by the next arm, not submitted with it. Needs a
//! GPU.

use eo_render::split_finish::{FinishPool, WORKERS};
use eo_render::{GpuContext, GpuOptions, read_mapped, wgpu};

fn ctx() -> GpuContext {
    let opts = GpuOptions::default();
    GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required for the split finish test")
}

fn buffer(ctx: &GpuContext, label: &str, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: 16, usage, mapped_at_creation: false })
}

#[test]
fn parts_run_in_their_order() {
    run_in_order(false);
}

/// With `--settled-uniforms` the workers get the parts only in `take`.
#[test]
fn held_parts_run_in_their_order() {
    run_in_order(true);
}

fn run_in_order(hold: bool) {
    let ctx = ctx();
    let copy = wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
    let seed = [7u32, 11, 13, 17];
    let seed_buf = buffer(&ctx, "seed", copy);
    ctx.queue.write_buffer(&seed_buf, 0, bytemuck::cast_slice(&seed));
    // more parts than workers: the round robin gives a worker two parts of one frame.
    let chain: Vec<wgpu::Buffer> = (0..2 * WORKERS + 2).map(|_| buffer(&ctx, "chain", copy)).collect();
    let readback = buffer(&ctx, "readback", wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);

    let pool = FinishPool::new(&ctx.device, WORKERS);
    pool.set_hold(hold);
    pool.arm();
    assert!(pool.armed());
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(&seed_buf, 0, &chain[0], 0, 16);
    for k in 0..chain.len() - 1 {
        pool.cut(&mut enc);
        enc.copy_buffer_to_buffer(&chain[k], 0, &chain[k + 1], 0, 16);
    }
    enc.copy_buffer_to_buffer(chain.last().unwrap(), 0, &readback, 0, 16);
    let cmds = pool.take(enc);
    assert_eq!(cmds.len(), chain.len(), "one command buffer a part, the last encoder's at the end");
    assert!(!pool.armed(), "take disarms");
    ctx.queue.submit(cmds);
    let got: Vec<u32> = bytemuck::pod_collect_to_vec(&read_mapped(&ctx, &readback).unwrap());
    assert_eq!(got, seed, "every part ran after the one before it");
}

#[test]
fn arm_drops_a_frame_left_behind() {
    let ctx = ctx();
    let copy = wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
    let target = buffer(&ctx, "target", copy);
    let ones = buffer(&ctx, "ones", copy);
    ctx.queue.write_buffer(&ones, 0, bytemuck::cast_slice(&[1u32; 4]));
    let readback = buffer(&ctx, "readback", wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);

    let pool = FinishPool::new(&ctx.device, WORKERS);
    // frames armed and cut, then abandoned (never taken): their parts write ones.
    pool.set_hold(true);
    pool.arm();
    let mut held = ctx.device.create_command_encoder(&Default::default());
    held.copy_buffer_to_buffer(&ones, 0, &target, 0, 16);
    pool.cut(&mut held);
    drop(held);
    pool.set_hold(false);
    pool.arm();
    let mut stale = ctx.device.create_command_encoder(&Default::default());
    stale.copy_buffer_to_buffer(&ones, 0, &target, 0, 16);
    pool.cut(&mut stale);
    drop(stale);
    // the next frame: nothing cut, so only its own encoder is submitted.
    pool.arm();
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(&target, 0, &readback, 0, 16);
    let cmds = pool.take(enc);
    assert_eq!(cmds.len(), 1, "the abandoned frame's part is not handed back");
    ctx.queue.submit(cmds);
    let got: Vec<u32> = bytemuck::pod_collect_to_vec(&read_mapped(&ctx, &readback).unwrap());
    assert_eq!(got, [0u32; 4], "the abandoned part never ran");

    // unarmed, `take` is a plain finish.
    let cmds = pool.take(ctx.device.create_command_encoder(&Default::default()));
    assert_eq!(cmds.len(), 1);
}
