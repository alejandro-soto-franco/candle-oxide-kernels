//! Checked geometry for the six shipped fused PTX entry points.
//!
//! These plans establish integer/index widths and required buffer extents,
//! not allocation identity, nonaliasing, data types or kernel semantics.

/// One of the shipped contiguous f32 bias operations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BiasKind {
    /// Add a bias.
    Add,
    /// Add bias and apply GELU (erf).
    GeluErf,
    /// Add bias then residual.
    Residual,
}

/// Host-side shape or buffer admission error.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LaunchError {
    /// At least one shape extent is zero.
    ZeroDimension,
    /// A required grid axis exceeds CUDA's basic limits.
    GridExtent,
    /// A shipped 32-bit column recurrence would wrap.
    IndexOverflow,
    /// Required f32 byte extent does not fit the host slice domain.
    ByteExtent,
    /// Provided buffer lengths do not match the ordered operand contract.
    BufferLength,
}

/// A checked host launch plan for the exact fused artifact entry.
///
/// Sizes are f32 element counts in PTX pointer-argument order. The caller
/// must still supply contiguous, correctly typed, sufficiently aligned
/// allocations in the same CUDA context and establish alias/race constraints.
/// This is deliberately not a safe kernel execution API.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FusedLaunchPlan {
    entry: &'static str,
    grid: [u32; 3],
    block: [u32; 3],
    elements: [usize; 4],
    count: usize,
    first_u64: Option<u64>,
}

const GRID_X_MAX: u64 = i32::MAX as u64;
const GRID_YZ_MAX: u64 = u16::MAX as u64;
const U32_LIMIT: u64 = 1u64 << 32;

fn positive(v: u64) -> Result<u64, LaunchError> {
    if v == 0 {
        Err(LaunchError::ZeroDimension)
    } else {
        Ok(v)
    }
}

fn grid_axis(v: u64, max: u64) -> Result<u32, LaunchError> {
    positive(v)?;
    if v > max {
        Err(LaunchError::GridExtent)
    } else {
        Ok(v as u32)
    }
}

fn product(factors: &[u64]) -> Result<usize, LaunchError> {
    let mut n = 1u128;
    for &v in factors {
        positive(v)?;
        n = n
            .checked_mul(u128::from(v))
            .ok_or(LaunchError::ByteExtent)?;
    }
    if n > (isize::MAX as u128) / 4 {
        return Err(LaunchError::ByteExtent);
    }
    Ok(n as usize)
}

/// Full-coverage column launch with a 32-bit starting index and recurrence.
/// The first post-body column may be d-1+stride; that value is used by
/// the loop-exit comparison. Limiting d+stride to 2^32 prevents wrapping
/// before that comparison, even when the initial column itself fits.
fn full_columns(d: u64) -> Result<[u32; 2], LaunchError> {
    positive(d)?;
    let blocks = d.div_ceil(256);
    let grid = grid_axis(blocks, GRID_X_MAX)?;
    let stride = blocks.checked_mul(256).ok_or(LaunchError::IndexOverflow)?;
    if stride >= U32_LIMIT || d.checked_add(stride).ok_or(LaunchError::IndexOverflow)? > U32_LIMIT {
        return Err(LaunchError::IndexOverflow);
    }
    Ok([grid, 256])
}

impl FusedLaunchPlan {
    /// Plan scale plus mask on scores [B,H,S,S] and mask [B,1,S,S].
    pub fn scale_mask(batch: u64, heads: u64, s: u64) -> Result<Self, LaunchError> {
        let y = grid_axis(heads, GRID_YZ_MAX)?;
        let z = grid_axis(batch, GRID_YZ_MAX)?;
        let ss = positive(s)?
            .checked_mul(s)
            .ok_or(LaunchError::IndexOverflow)?;
        let [x, block] = full_columns(ss)?;
        let scores = product(&[batch, heads, ss])?;
        let mask = product(&[batch, ss])?;
        Ok(Self {
            entry: "fused_scale_mask_f32",
            grid: [x, y, z],
            block: [block, 1, 1],
            elements: [scores, mask, scores, 0],
            count: 3,
            first_u64: Some(ss),
        })
    }

    /// Plan a bias operation over [rows,d] with bias[d].
    pub fn bias(kind: BiasKind, rows: u64, d: u64) -> Result<Self, LaunchError> {
        let y = grid_axis(rows, GRID_YZ_MAX)?;
        let [x, block] = full_columns(d)?;
        let n = product(&[rows, d])?;
        let bias = product(&[d])?;
        let (entry, elements, count) = match kind {
            BiasKind::Add => ("fused_bias_f32", [n, bias, n, 0], 3),
            BiasKind::GeluErf => ("fused_bias_gelu_erf_f32", [n, bias, n, 0], 3),
            BiasKind::Residual => ("fused_bias_residual_f32", [n, bias, n, n], 4),
        };
        Ok(Self {
            entry,
            grid: [x, y, 1],
            block: [block, 1, 1],
            elements,
            count,
            first_u64: Some(d),
        })
    }

    /// Plan a contiguous [B,D1,D2,d] to [B,D2,D1,d] permutation.
    pub fn permute12(batch: u64, d1: u64, d2: u64, d: u64) -> Result<Self, LaunchError> {
        let z = grid_axis(batch, GRID_YZ_MAX)?;
        let y = grid_axis(d1, GRID_YZ_MAX)?;
        let x = grid_axis(d2, GRID_X_MAX)?;
        positive(d)?;
        let block = (d.div_ceil(32).min(8) * 32) as u32;
        if d.checked_add(u64::from(block))
            .ok_or(LaunchError::IndexOverflow)?
            > U32_LIMIT
        {
            return Err(LaunchError::IndexOverflow);
        }
        let n = product(&[batch, d1, d2, d])?;
        Ok(Self {
            entry: "fused_permute12_f32",
            grid: [x, y, z],
            block: [block, 1, 1],
            elements: [n, n, 0, 0],
            count: 2,
            first_u64: Some(d),
        })
    }

    /// Plan fused scale, mask and row softmax on [B,H,S,S].
    /// The shipped PTX requires exactly one warp per block.
    pub fn scale_mask_softmax(batch: u64, heads: u64, s: u64) -> Result<Self, LaunchError> {
        let x = grid_axis(s, GRID_X_MAX)?;
        let y = grid_axis(heads, GRID_YZ_MAX)?;
        let z = grid_axis(batch, GRID_YZ_MAX)?;
        let n = product(&[batch, heads, s, s])?;
        let mask = product(&[batch, s, s])?;
        Ok(Self {
            entry: "fused_scale_mask_softmax_f32",
            grid: [x, y, z],
            block: [32, 1, 1],
            elements: [n, mask, n, 0],
            count: 3,
            first_u64: None,
        })
    }

    /// Entry name in the fused PTX module.
    pub fn entry(&self) -> &'static str {
        self.entry
    }
    /// CUDA grid dimensions, x/y/z.
    pub fn grid(&self) -> [u32; 3] {
        self.grid
    }
    /// CUDA block dimensions, x/y/z.
    pub fn block(&self) -> [u32; 3] {
        self.block
    }
    /// The first u64 scalar, when present (ss or d), before pointer arguments.
    pub fn first_u64(&self) -> Option<u64> {
        self.first_u64
    }
    /// Exact ordered f32 operand lengths, including output.
    pub fn operand_elements(&self) -> &[usize] {
        &self.elements[..self.count]
    }
    /// Compare exact lengths. This does not establish type, pointer validity,
    /// context, contiguity, mutual nonaliasing, or execution correctness.
    pub fn validate_operand_elements(&self, lengths: &[usize]) -> Result<(), LaunchError> {
        if lengths == self.operand_elements() {
            Ok(())
        } else {
            Err(LaunchError::BufferLength)
        }
    }
}
