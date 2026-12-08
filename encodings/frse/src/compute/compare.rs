// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::BoolArray;
use vortex_array::scalar_fn::builtin::compare::CompareKernel;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_buffer::BitBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;

use crate::Frse;
use crate::compute::BlockSelectionMask;
use crate::compute::bitmap_to_bit_buffer;
use crate::compute::scalar_bytes;
use crate::compute::selection_mask_for_block;

impl CompareKernel for Frse {
    fn compare(
        lhs: ArrayView<'_, Self>,
        rhs: &ArrayRef,
        operator: CompareOperator,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let Some(constant) = rhs.as_constant() else {
            return Ok(None);
        };
        let Some(needle) = scalar_bytes(constant) else {
            return Ok(None);
        };

        let validity = lhs
            .validity()?
            .union_nullability(constant.dtype().nullability());
        if lhs.is_empty() {
            return Ok(Some(
                BoolArray::new(BitBuffer::empty(), validity).into_array(),
            ));
        }

        let sel_mask = selection_mask_for_block(lhs, ctx);
        if matches!(sel_mask, BlockSelectionMask::AllFalse) {
            return Ok(Some(
                BoolArray::new(BitBuffer::new_unset(lhs.len()), validity).into_array(),
            ));
        }
        let sel_words = sel_mask.as_words();

        let block = match operator {
            CompareOperator::Eq | CompareOperator::NotEq => match lhs.data().block_if_loaded() {
                Some(block) => block,
                None => {
                    let block_ref = lhs.data().block_ref()?;
                    if !block_ref.might_contain(&needle) {
                        let bits = match operator {
                            CompareOperator::Eq => BitBuffer::new_unset(lhs.len()),
                            CompareOperator::NotEq => BitBuffer::new_set(lhs.len()),
                            _ => unreachable!(),
                        };
                        return Ok(Some(BoolArray::new(bits, validity).into_array()));
                    }
                    lhs.data().block_from_ref(&block_ref)?
                }
            },
            _ => lhs.data().block()?,
        };
        let bits = match operator {
            CompareOperator::Eq if !block.prune().might_contain(&needle) => {
                BitBuffer::new_unset(lhs.len())
            }
            CompareOperator::NotEq if !block.prune().might_contain(&needle) => {
                BitBuffer::new_set(lhs.len())
            }
            _ => {
                let mut words = Vec::new();
                let filter = block.filter().with_optional_selection_mask(sel_words);
                let res = match operator {
                    CompareOperator::Eq => filter.eq(&needle, &mut words),
                    CompareOperator::NotEq => filter.ne(&needle, &mut words),
                    CompareOperator::Lt => filter.lt(&needle, &mut words),
                    CompareOperator::Lte => filter.le(&needle, &mut words),
                    CompareOperator::Gt => filter.gt(&needle, &mut words),
                    CompareOperator::Gte => filter.ge(&needle, &mut words),
                };
                res.map_err(|e| vortex_err!("FRSE compare filter failed: {e}"))?;
                bitmap_to_bit_buffer(lhs, words)
            }
        };

        Ok(Some(BoolArray::new(bits, validity).into_array()))
    }
}
