//! Bounded physical replay of the exact shipped PTX, with independent host references.
use candle_oxide_kernels::{
    self as k,
    launch::{BiasKind, FusedLaunchPlan as P},
};
use cudarc::{
    driver::{CudaContext, CudaModule, CudaStream, LaunchConfig, PushKernelArg},
    nvrtc::Ptx,
};
use std::sync::Arc;

fn config(p: &P) -> LaunchConfig {
    let [x, y, z] = p.grid();
    let [bx, by, bz] = p.block();
    LaunchConfig {
        grid_dim: (x, y, z),
        block_dim: (bx, by, bz),
        shared_mem_bytes: 0,
    }
}
fn close(a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len());
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!(
            x.is_finite() && (x - y).abs() <= tol * (1.0 + y.abs()),
            "element {i}: {x} vs {y}"
        );
    }
}
fn samples(n: usize, offset: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i + offset) % 23) as i32 - 11) as f32 / 8.0)
        .collect()
}
fn bias(stream: &Arc<CudaStream>, m: &Arc<CudaModule>, kind: BiasKind) {
    let d = 257u64;
    let rows = 3u64;
    let p = P::bias(kind, rows, d).unwrap();
    let sizes = p.operand_elements();
    let n = sizes[0];
    let x = samples(n, 1);
    let b = samples(d as usize, 7);
    let res = samples(n, 11);
    let dx = stream.clone_htod(&x).unwrap();
    let db = stream.clone_htod(&b).unwrap();
    let dr = stream.clone_htod(&res).unwrap();
    let mut out = stream.alloc_zeros::<f32>(n).unwrap();
    let f = m.load_function(p.entry()).unwrap();
    let mut builder = stream.launch_builder(&f);
    builder.arg(&d).arg(&dx).arg(&db);
    if kind == BiasKind::Residual {
        builder.arg(&dr);
    }
    builder.arg(&mut out);
    // SAFETY: p verifies the shipped launch geometry and operand lengths; each
    // buffer is an independent contiguous f32 allocation of the required size,
    // d is a u64 and the caller dispatches the matching literal PTX signature.
    unsafe {
        builder.launch(config(&p)).unwrap();
    }
    stream.synchronize().unwrap();
    let actual = stream.clone_dtoh(&out).unwrap();
    let expected: Vec<f32> = x
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let t = *v + b[i % d as usize];
            match kind {
                BiasKind::Add => t,
                BiasKind::Residual => t + res[i],
                BiasKind::GeluErf => {
                    0.5 * t * (1.0 + libm::erff(t * std::f32::consts::FRAC_1_SQRT_2))
                }
            }
        })
        .collect();
    if kind == BiasKind::GeluErf {
        close(&actual, &expected, 2e-5)
    } else {
        assert_eq!(
            actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
    println!("{}: {} outputs", p.entry(), n);
}
fn mask(stream: &Arc<CudaStream>, m: &Arc<CudaModule>, softmax: bool) {
    let (batch, heads, s) = (2u64, 2u64, if softmax { 35u64 } else { 17u64 });
    let p = if softmax {
        P::scale_mask_softmax(batch, heads, s)
    } else {
        P::scale_mask(batch, heads, s)
    }
    .unwrap();
    let n = p.operand_elements()[0];
    let mn = p.operand_elements()[1];
    let ss = s * s;
    let mut x = samples(n, 3);
    let mut mask = samples(mn, 5);
    x[0] = -0.0;
    mask[0] = -0.0;
    let scale = 0.5f32;
    let dx = stream.clone_htod(&x).unwrap();
    let dm = stream.clone_htod(&mask).unwrap();
    let mut out = stream.alloc_zeros::<f32>(n).unwrap();
    let f = m.load_function(p.entry()).unwrap();
    let mut builder = stream.launch_builder(&f);
    if !softmax {
        builder.arg(&ss);
    }
    builder.arg(&dx).arg(&dm).arg(&mut out).arg(&scale);
    // SAFETY: literal PTX signature selected through a checked plan. All operands
    // are separately allocated, contiguous f32 storage with exact lengths.
    unsafe {
        builder.launch(config(&p)).unwrap();
    }
    stream.synchronize().unwrap();
    let actual = stream.clone_dtoh(&out).unwrap();
    let mut expected: Vec<f32> = x
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let b = i / (heads * ss) as usize;
            let col = i % ss as usize;
            (*v * scale + 0.0) + mask[b * ss as usize + col]
        })
        .collect();
    if softmax {
        for row in expected.chunks_mut(s as usize) {
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f64;
            for v in row.iter_mut() {
                *v = (*v - max).exp();
                sum += f64::from(*v);
            }
            for v in row.iter_mut() {
                *v = (f64::from(*v) / sum) as f32;
            }
        }
        close(&actual, &expected, 2e-5);
        for row in actual.chunks(s as usize) {
            assert!((row.iter().sum::<f32>() - 1.0).abs() < 5e-5);
        }
    } else {
        assert_eq!(
            actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
    println!("{}: {} outputs", p.entry(), n);
}
fn permute(stream: &Arc<CudaStream>, m: &Arc<CudaModule>) {
    let (b, d1, d2, d) = (2usize, 3usize, 4usize, 65usize);
    let p = P::permute12(b as u64, d1 as u64, d2 as u64, d as u64).unwrap();
    let n = p.operand_elements()[0];
    let x: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let dx = stream.clone_htod(&x).unwrap();
    let mut out = stream.alloc_zeros::<f32>(n).unwrap();
    let f = m.load_function(p.entry()).unwrap();
    let darg = d as u64;
    let mut builder = stream.launch_builder(&f);
    builder.arg(&darg).arg(&dx).arg(&mut out);
    // SAFETY: checked shape and exact lengths, distinct buffers, literal PTX ABI.
    unsafe {
        builder.launch(config(&p)).unwrap();
    }
    stream.synchronize().unwrap();
    let y = stream.clone_dtoh(&out).unwrap();
    for batch in 0..b {
        for i in 0..d1 {
            for j in 0..d2 {
                for col in 0..d {
                    assert_eq!(
                        y[((batch * d2 + j) * d1 + i) * d + col],
                        x[((batch * d1 + i) * d2 + j) * d + col]
                    );
                }
            }
        }
    }
    println!("{}: {} outputs", p.entry(), n);
}

fn main() {
    let ctx = CudaContext::new(0).expect("physical CUDA device is required");
    let stream = ctx.default_stream();
    let mut entries = 0usize;
    for (src, names) in [
        (k::BINARY, k::BINARY_ENTRIES),
        (k::UNARY, k::UNARY_ENTRIES),
        (k::FUSED, k::FUSED_ENTRIES),
    ] {
        let m = ctx.load_module(Ptx::from_src(src.to_owned())).unwrap();
        for name in names {
            m.load_function(name).unwrap();
            entries += 1;
        }
    }
    assert_eq!(entries, 52);
    println!("physical module admission: {entries} entry points");
    let m = ctx.load_module(Ptx::from_src(k::FUSED.to_owned())).unwrap();
    for kind in [BiasKind::Add, BiasKind::Residual, BiasKind::GeluErf] {
        bias(&stream, &m, kind);
    }
    mask(&stream, &m, false);
    permute(&stream, &m);
    mask(&stream, &m, true);
    println!("physical fused replay PASS");
}
