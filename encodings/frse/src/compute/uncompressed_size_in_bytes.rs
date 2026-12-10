// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::mem::size_of;

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_aggregates::uncompressed_size_in_bytes::UncompressedSizeInBytes;
use vortex_array::aggregate_fn::kernels::DynAggregateKernel;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::varbinview::BinaryView;
use vortex_array::scalar::Scalar;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_mask::Mask;

use crate::Frse;

/// Computes the canonical `VarBinView` uncompressed byte size from FRSE's `O(1)` per-row byte
/// lengths without decoding string payloads.
#[derive(Debug)]
pub(crate) struct FrseUncompressedSizeKernel;

impl DynAggregateKernel for FrseUncompressedSizeKernel {
    fn aggregate(
        &self,
        aggregate_fn: &AggregateFnRef,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>> {
        if !aggregate_fn.is::<UncompressedSizeInBytes>() {
            return Ok(None);
        }

        let Some(frse) = batch.as_opt::<Frse>() else {
            return Ok(None);
        };

        Ok(Some(Scalar::from(uncompressed_size(frse, ctx)?)))
    }
}

fn uncompressed_size(frse: ArrayView<'_, Frse>, ctx: &mut ExecutionCtx) -> VortexResult<u64> {
    const CHUNK: usize = 1024;

    let len = frse.len();
    let validity = frse.validity()?.execute_mask(len, ctx)?;
    let slice_start = frse.data().slice_start();

    let mut data_bytes: usize = 0;
    match &validity {
        Mask::AllTrue(_) => {
            if len > 0 {
                let page = frse.data().page();
                let mut lengths = [0u32; CHUNK];
                accumulate_range_bytes(page, slice_start, 0..len, &mut lengths, &mut data_bytes)?;
            }
        }
        Mask::AllFalse(_) => {}
        Mask::Values(values) => {
            let page = frse.data().page();
            let mut lengths = [0u32; CHUNK];
            for &(start, end) in values.slices() {
                accumulate_range_bytes(page, slice_start, start..end, &mut lengths, &mut data_bytes)?;
            }
        }
    }

    len.checked_mul(size_of::<BinaryView>())
        .and_then(|size| size.checked_add(data_bytes))
        .and_then(|size| u64::try_from(size).ok())
        .and_then(|size| size.checked_add(validity_size(validity)))
        .ok_or_else(|| vortex_err!("FRSE uncompressed size overflowed"))
}

fn accumulate_range_bytes(
    page: frse::FrsePage<'_>,
    slice_start: u32,
    range: std::ops::Range<usize>,
    buf: &mut [u32],
    data_bytes: &mut usize,
) -> VortexResult<()> {
    let rows = page.rows();
    let chunk_cap = buf.len();
    let mut pos = range.start;
    while pos < range.end {
        let chunk_len = (range.end - pos).min(chunk_cap);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "slice_start + pos + chunk_len <= slice_stop <= u32::MAX"
        )]
        let block_start = slice_start + pos as u32;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "slice_start + pos + chunk_len <= slice_stop <= u32::MAX"
        )]
        let block_end = slice_start + (pos + chunk_len) as u32;
        rows.byte_lengths_range(block_start..block_end, &mut buf[..chunk_len])
            .map_err(|e| vortex_err!("FRSE byte_lengths_range failed: {e}"))?;
        for &byte_len in &buf[..chunk_len] {
            let byte_len = byte_len as usize;
            if byte_len > BinaryView::MAX_INLINED_SIZE {
                *data_bytes = data_bytes
                    .checked_add(byte_len)
                    .ok_or_else(|| vortex_err!("FRSE uncompressed size overflowed"))?;
            }
        }
        pos += chunk_len;
    }
    Ok(())
}

fn validity_size(validity: Mask) -> u64 {
    match validity {
        Mask::AllTrue(_) => 0,
        Mask::AllFalse(length) => ConstantArray::new(false, length).into_array().nbytes(),
        Mask::Values(values) => values.len().div_ceil(u8::BITS as usize) as u64,
    }
}
