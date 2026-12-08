// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::mem::size_of;

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::fns::uncompressed_size_in_bytes::UncompressedSizeInBytes;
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
    let len = frse.len();
    let validity = frse.validity()?.execute_mask(len, ctx)?;
    let block = frse.data().block()?;
    let rows = block.rows();
    let slice_start = frse.data().slice_start();

    let mut data_bytes: usize = 0;
    match &validity {
        Mask::AllTrue(_) => {
            for i in 0..len {
                let row_id = u32::try_from(slice_start + i)
                    .map_err(|_| vortex_err!("FRSE row_id overflows u32"))?;
                let byte_len = rows
                    .byte_len(row_id)
                    .map_err(|e| vortex_err!("FRSE byte_len failed: {e}"))?
                    as usize;
                if byte_len > BinaryView::MAX_INLINED_SIZE {
                    data_bytes = data_bytes
                        .checked_add(byte_len)
                        .ok_or_else(|| vortex_err!("FRSE uncompressed size overflowed"))?;
                }
            }
        }
        Mask::AllFalse(_) => {}
        Mask::Values(values) => {
            for &i in values.indices() {
                let row_id = u32::try_from(slice_start + i)
                    .map_err(|_| vortex_err!("FRSE row_id overflows u32"))?;
                let byte_len = rows
                    .byte_len(row_id)
                    .map_err(|e| vortex_err!("FRSE byte_len failed: {e}"))?
                    as usize;
                if byte_len > BinaryView::MAX_INLINED_SIZE {
                    data_bytes = data_bytes
                        .checked_add(byte_len)
                        .ok_or_else(|| vortex_err!("FRSE uncompressed size overflowed"))?;
                }
            }
        }
    }

    len.checked_mul(size_of::<BinaryView>())
        .and_then(|size| size.checked_add(data_bytes))
        .and_then(|size| u64::try_from(size).ok())
        .and_then(|size| size.checked_add(validity_size(validity)))
        .ok_or_else(|| vortex_err!("FRSE uncompressed size overflowed"))
}

fn validity_size(validity: Mask) -> u64 {
    match validity {
        Mask::AllTrue(_) => 0,
        Mask::AllFalse(length) => ConstantArray::new(false, length).into_array().nbytes(),
        Mask::Values(values) => values.len().div_ceil(u8::BITS as usize) as u64,
    }
}
