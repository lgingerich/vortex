// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::fns::is_constant::IsConstant;
use vortex_array::aggregate_fn::fns::is_constant::make_is_constant_partial_dtype;
use vortex_array::aggregate_fn::kernels::DynAggregateKernel;
use vortex_array::arrays::varbin::varbin_scalar;
use vortex_array::dtype::Nullability;
use vortex_array::scalar::Scalar;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;

use crate::Frse;

/// FRSE-specific `IsConstant` aggregate kernel backed by zero-copy `value_min == value_max`
/// without canonicalizing the string payload.
#[derive(Debug)]
pub(crate) struct FrseIsConstantKernel;

impl DynAggregateKernel for FrseIsConstantKernel {
    fn aggregate(
        &self,
        aggregate_fn: &AggregateFnRef,
        batch: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>> {
        if !aggregate_fn.is::<IsConstant>() {
            return Ok(None);
        }

        let Some(frse) = batch.as_opt::<Frse>() else {
            return Ok(None);
        };

        let partial_dtype = make_is_constant_partial_dtype(batch.dtype());
        if frse.is_empty() {
            return Ok(Some(Scalar::null(partial_dtype)));
        }

        let all_invalid = batch.all_invalid(ctx)?;
        if all_invalid {
            return Ok(Some(Scalar::struct_(
                partial_dtype,
                vec![
                    Scalar::bool(true, Nullability::NonNullable),
                    Scalar::null(batch.dtype().as_nullable()),
                ],
            )));
        }

        let all_valid = batch.all_valid(ctx)?;
        if !all_valid {
            // Mixed nulls and non-nulls can never be constant.
            return Ok(Some(Scalar::struct_(
                partial_dtype,
                vec![
                    Scalar::bool(false, Nullability::NonNullable),
                    Scalar::null(batch.dtype().as_nullable()),
                ],
            )));
        }

        // Block-level min/max cover the unsliced block; let sliced arrays fall back.
        if !frse.data().is_unsliced() {
            return Ok(None);
        }

        let pruner = frse.data().pruner()?;
        let nullable_dtype = batch.dtype().as_nullable();
        let (is_const, constant_value) =
            if let Some((min_bytes, max_bytes)) = pruner.value_min_max() {
                if min_bytes == max_bytes {
                    (
                        true,
                        varbin_scalar(ByteBuffer::copy_from(min_bytes), &nullable_dtype),
                    )
                } else {
                    (false, Scalar::null(nullable_dtype))
                }
            } else {
                let block = pruner.into_block()?;
                let block_pruner = block.prune();
                let (Some(min_bytes), Some(max_bytes)) =
                    (block_pruner.value_min(), block_pruner.value_max())
                else {
                    return Ok(None);
                };
                if min_bytes == max_bytes {
                    (
                        true,
                        varbin_scalar(ByteBuffer::copy_from(min_bytes), &nullable_dtype),
                    )
                } else {
                    (false, Scalar::null(nullable_dtype))
                }
            };

        Ok(Some(Scalar::struct_(
            partial_dtype,
            vec![
                Scalar::bool(is_const, Nullability::NonNullable),
                constant_value,
            ],
        )))
    }
}
