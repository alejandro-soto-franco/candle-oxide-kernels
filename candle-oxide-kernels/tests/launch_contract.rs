use candle_oxide_kernels::{
    has_entry,
    launch::{BiasKind, FusedLaunchPlan as P, LaunchError as E},
    FUSED_MODULE,
};

#[test]
fn checked_geometry_matches_the_fused_interface() {
    let p = P::scale_mask(2, 3, 17).unwrap();
    assert_eq!(p.grid(), [2, 3, 2]);
    assert_eq!(p.block(), [256, 1, 1]);
    assert_eq!(p.first_u64(), Some(289));
    assert_eq!(p.operand_elements(), &[1734, 578, 1734]);
    let p = P::bias(BiasKind::Residual, 7, 257).unwrap();
    assert_eq!(p.grid(), [2, 7, 1]);
    assert_eq!(p.operand_elements(), &[1799, 257, 1799, 1799]);
    let p = P::permute12(2, 3, 4, 65).unwrap();
    assert_eq!(p.grid(), [4, 3, 2]);
    assert_eq!(p.block(), [96, 1, 1]);
    assert_eq!(p.operand_elements(), &[1560, 1560]);
    let p = P::scale_mask_softmax(2, 3, 17).unwrap();
    assert_eq!(p.grid(), [17, 3, 2]);
    assert_eq!(p.block(), [32, 1, 1]);
    assert_eq!(p.first_u64(), None);
    assert_eq!(p.operand_elements(), &[1734, 578, 1734]);
    assert!(p.validate_operand_elements(&[1734, 578, 1734]).is_ok());
    assert_eq!(
        p.validate_operand_elements(&[1734, 577, 1734]),
        Err(E::BufferLength)
    );
    assert!(has_entry(FUSED_MODULE, p.entry()));
}

#[test]
fn rejects_column_recurrence_wrap_even_when_width_is_u32() {
    // At d=2^31, initial d-1 + stride is exactly u32::MAX.
    let limit = 1u64 << 31;
    if usize::BITS >= 64 {
        assert!(P::bias(BiasKind::Add, 1, limit).is_ok());
        assert!(P::scale_mask(1, 1, 46340).is_ok());
    }
    assert_eq!(P::bias(BiasKind::Add, 1, limit + 1), Err(E::IndexOverflow));
    assert_eq!(
        P::bias(BiasKind::Add, 1, u32::MAX as u64),
        Err(E::IndexOverflow)
    );
    assert_eq!(P::scale_mask(1, 1, 46341), Err(E::IndexOverflow));
    assert_eq!(
        P::permute12(1, 1, 1, u32::MAX as u64),
        Err(E::IndexOverflow)
    );
}

#[test]
fn rejects_invalid_grid_and_total_extent() {
    assert_eq!(P::scale_mask(0, 1, 3), Err(E::ZeroDimension));
    assert_eq!(P::bias(BiasKind::Add, 65536, 3), Err(E::GridExtent));
    assert_eq!(P::permute12(1, 1, 1u64 << 31, 3), Err(E::GridExtent));
    assert_eq!(
        P::scale_mask_softmax(65535, 65535, i32::MAX as u64),
        Err(E::ByteExtent)
    );
    assert_eq!(P::scale_mask(1, 1, u64::MAX), Err(E::IndexOverflow));
}
