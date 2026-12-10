// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::fns::min_max::MinMax;
use vortex_array::aggregate_fn::fns::min_max::make_minmax_dtype;
use vortex_array::aggregate_fn::kernels::DynAggregateKernel;
use vortex_array::arrays::varbin::varbin_scalar;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_mask::Mask;

use crate::Frse;
use crate::FrseArraySlotsExt;

/// FRSE-specific `MinMax` aggregate kernel backed by [`FrsePage::compute_min_max`](frse::FrsePage::compute_min_max).
#[derive(Debug)]
pub(crate) struct FrseMinMaxKernel;

fn page_null_count(page: frse::FrsePage<'_>) -> usize {
    let row_count = page.row_count() as usize;
    if page.all_null() {
        return row_count;
    }
    let Some(bitmap) = page.validity_bitmap() else {
        return 0;
    };
    let full_bytes = row_count / 8;
    let rem_bits = row_count % 8;
    let mut valid: usize = bitmap[..full_bytes]
        .iter()
        .map(|b| b.count_ones() as usize)
        .sum();
    if rem_bits > 0 {
        let tail_mask = (1u8 << rem_bits) - 1;
        valid += (bitmap[full_bytes] & tail_mask).count_ones() as usize;
    }
    row_count - valid
}

impl DynAggregateKernel for FrseMinMaxKernel {
    fn aggregate(
        &self,
        aggregate_fn: &AggregateFnRef,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>> {
        if !aggregate_fn.is::<MinMax>() {
            return Ok(None);
        }

        let Some(frse) = batch.as_opt::<Frse>() else {
            return Ok(None);
        };

        // Block-level min/max cover the unsliced block; let sliced arrays fall back.
        if !frse.data().is_unsliced() {
            return Ok(None);
        }

        let struct_dtype = make_minmax_dtype(batch.dtype());
        if frse.is_empty() {
            return Ok(Some(Scalar::null(struct_dtype)));
        }

        let page = frse.data().page();

        // Guard against out-of-band masking (`MaskReduce`) that added nulls to `validity_child`
        // without re-encoding `wire_bytes`.
        if frse.validity_child().is_some() {
            match frse.validity()?.execute_mask(frse.len(), ctx)? {
                Mask::AllFalse(_) => return Ok(Some(Scalar::null(struct_dtype))),
                Mask::AllTrue(_) => {}
                Mask::Values(values) => {
                    let vortex_nulls = values.len() - values.true_count();
                    if page_null_count(page) != vortex_nulls {
                        return Ok(None);
                    }
                }
            }
        } else if matches!(frse.validity()?, Validity::AllInvalid) {
            return Ok(Some(Scalar::null(struct_dtype)));
        }

        if page.all_null() {
            return Ok(Some(Scalar::null(struct_dtype)));
        }

        let Some((min_bytes, max_bytes)) = page.compute_min_max() else {
            return Ok(Some(Scalar::null(struct_dtype)));
        };

        let value_dtype = frse.dtype().as_nonnullable();
        let min_scalar = varbin_scalar(ByteBuffer::from(min_bytes), &value_dtype);
        let max_scalar = varbin_scalar(ByteBuffer::from(max_bytes), &value_dtype);

        Ok(Some(Scalar::struct_(
            struct_dtype,
            vec![min_scalar, max_scalar],
        )))
    }
}
