// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_aggregates::min_max::MinMax;
use vortex_aggregates::min_max::make_minmax_dtype;
use vortex_array::aggregate_fn::kernels::DynAggregateKernel;
use vortex_array::arrays::varbin::varbin_scalar;
use vortex_array::scalar::Scalar;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_mask::Mask;

use crate::Frse;

/// FRSE-specific `MinMax` aggregate kernel backed by [`FrsePage::compute_min_max`](frse::FrsePage::compute_min_max).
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

        // Block-level min/max cover the unsliced block; let sliced arrays fall back.
        if !frse.data().is_unsliced() {
            return Ok(None);
        }

        let struct_dtype = make_minmax_dtype(batch.dtype());
        if frse.is_empty() {
            return Ok(Some(Scalar::null(struct_dtype)));
        }

        // Vortex owns validity in `validity_child` (encoded with `store_validity = false`, so null
        // rows are stored as empty strings in `wire_bytes`). Only use `page.compute_min_max()`
        // when all rows are valid; fall back when partial nulls exist.
        match frse.validity()?.execute_mask(frse.len(), ctx)? {
            Mask::AllFalse(_) => return Ok(Some(Scalar::null(struct_dtype))),
            Mask::AllTrue(_) => {}
            Mask::Values(_) => return Ok(None),
        }

        let Some((min_bytes, max_bytes)) = frse.data().page().compute_min_max() else {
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
