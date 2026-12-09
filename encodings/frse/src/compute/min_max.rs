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

/// FRSE-specific `MinMax` aggregate kernel backed by zero-copy `FrseBlockRef::value_min/max()`
/// with fallback to `FrseBlock::prune().value_min/max()`.
#[derive(Debug)]
pub(crate) struct FrseMinMaxKernel;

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

        // Block-level zone maps cover the unsliced block; let sliced arrays fall back.
        if !frse.data().is_unsliced() {
            return Ok(None);
        }

        let struct_dtype = make_minmax_dtype(batch.dtype());
        if frse.is_empty() {
            return Ok(Some(Scalar::null(struct_dtype)));
        }

        let pruner = frse.data().pruner()?;

        // Guard against out-of-band masking (`MaskReduce`) that added nulls to `validity_child`
        // without re-encoding `wire_bytes`.
        if frse.validity_child().is_some() {
            match frse.validity()?.execute_mask(frse.len(), ctx)? {
                Mask::AllFalse(_) => return Ok(Some(Scalar::null(struct_dtype))),
                Mask::AllTrue(_) => {}
                Mask::Values(values) => {
                    let vortex_nulls = values.len() - values.true_count();
                    if pruner.null_count() as usize != vortex_nulls {
                        return Ok(None);
                    }
                }
            }
        } else if matches!(frse.validity()?, Validity::AllInvalid) {
            return Ok(Some(Scalar::null(struct_dtype)));
        }

        if pruner.valid_count() == 0 {
            return Ok(Some(Scalar::null(struct_dtype)));
        }

        let value_dtype = frse.dtype().as_nonnullable();
        let (min_scalar, max_scalar) = if let Some((min_bytes, max_bytes)) = pruner.value_min_max()
        {
            (
                varbin_scalar(ByteBuffer::copy_from(min_bytes), &value_dtype),
                varbin_scalar(ByteBuffer::copy_from(max_bytes), &value_dtype),
            )
        } else {
            let block = pruner.into_block()?;
            let block_pruner = block.prune();
            let (Some(min_bytes), Some(max_bytes)) =
                (block_pruner.value_min(), block_pruner.value_max())
            else {
                return Ok(Some(Scalar::null(struct_dtype)));
            };
            (
                varbin_scalar(ByteBuffer::copy_from(min_bytes), &value_dtype),
                varbin_scalar(ByteBuffer::copy_from(max_bytes), &value_dtype),
            )
        };

        Ok(Some(Scalar::struct_(
            struct_dtype,
            vec![min_scalar, max_scalar],
        )))
    }
}
