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
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;

use crate::Frse;

/// FRSE-specific `MinMax` aggregate kernel backed by `FrseBlock::prune().value_min/max()`.
#[derive(Debug)]
pub(crate) struct FrseMinMaxKernel;

impl DynAggregateKernel for FrseMinMaxKernel {
    fn aggregate(
        &self,
        aggregate_fn: &AggregateFnRef,
        batch: &ArrayRef,
        _ctx: &mut ExecutionCtx,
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

        let block = frse.data().block()?;
        let pruner = block.prune();
        let (Some(min_bytes), Some(max_bytes)) = (pruner.value_min(), pruner.value_max()) else {
            return Ok(Some(Scalar::null(struct_dtype)));
        };

        let value_dtype = frse.dtype().as_nonnullable();
        let min_scalar = varbin_scalar(ByteBuffer::copy_from(min_bytes), &value_dtype);
        let max_scalar = varbin_scalar(ByteBuffer::copy_from(max_bytes), &value_dtype);
        Ok(Some(Scalar::struct_(
            struct_dtype,
            vec![min_scalar, max_scalar],
        )))
    }
}
