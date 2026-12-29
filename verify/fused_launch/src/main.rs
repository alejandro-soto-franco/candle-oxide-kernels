use candle_oxide_kernels::launch::{BiasKind, FusedLaunchPlan as P};
use ferrum_gpu_core::checked_allocation_bytes;
use tarskian::{Op, Program};

fn main() {
    assert_eq!(usize::BITS, 64);
    let add = Program::checked(vec![Op::A, Op::B, Op::Add]).unwrap();
    let mul = Program::checked(vec![Op::A, Op::B, Op::Mul]).unwrap();
    let mut checks = 0;
    let mut rejected = 0;
    let mut check = |d: u64| {
        let stride = (u128::from(d).div_ceil(256)) * 256;
        let exact = d > 0 && stride < 1u128 << 32 && u128::from(d) + stride <= 1u128 << 32;
        let result = P::bias(BiasKind::Add, 1, d);
        assert_eq!(result.is_ok(), exact, "width {d}");
        if let Ok(plan) = result {
            let grid = u64::from(plan.grid()[0]);
            let st = mul.eval(grid, 256).unwrap();
            assert_eq!(u128::from(st), stride);
            let last = add.eval(d - 1, st).unwrap();
            assert!(u32::try_from(last).is_ok());
            assert_eq!(
                checked_allocation_bytes(d as usize, 4),
                Some(d as usize * 4)
            );
        } else {
            rejected += 1;
        }
        checks += 1;
    };
    for d in [
        0,
        1,
        31,
        32,
        33,
        255,
        256,
        257,
        65535,
        65536,
        1 << 31,
        (1 << 31) + 1,
        u32::MAX as u64,
        u64::MAX,
    ] {
        check(d);
    }
    for d in ((1u64 << 31) - 1024)..=((1u64 << 31) + 1024) {
        check(d);
    }
    let mut seed = 0xb5ad4eceda1ce2a9u64;
    for _ in 0..4096 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        check(seed & u64::from(u32::MAX));
    }
    for s in 46300..=46400u64 {
        let ss = mul.eval(s, s).unwrap();
        assert_eq!(
            P::scale_mask(1, 1, s).is_ok(),
            P::bias(BiasKind::Add, 1, ss).is_ok()
        );
    }
    println!(
        "{{\"column_width_controls\":{checks},\"rejected\":{rejected},\"scale_mask_square_controls\":101,\"tarskian\":\"0.1.0-alpha.1\",\"ferrum_core\":\"0.4.0\",\"scope\":\"finite integer admission, not executed-kernel or pointer proof\"}}"
    );
}
