// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Bound;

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
            CompareOperator::Eq | CompareOperator::NotEq => lhs.data().block_unless_pruned(
                |r| r.might_contain(&needle),
                |b| b.prune().might_contain(&needle),
            )?,
            CompareOperator::Lt => lhs.data().block_unless_pruned(
                |r| r.might_contain_range(Bound::Unbounded, Bound::Excluded(&needle)),
                |b| {
                    b.prune()
                        .might_contain_range(Bound::Unbounded, Bound::Excluded(&needle))
                },
            )?,
            CompareOperator::Lte => lhs.data().block_unless_pruned(
                |r| r.might_contain_range(Bound::Unbounded, Bound::Included(&needle)),
                |b| {
                    b.prune()
                        .might_contain_range(Bound::Unbounded, Bound::Included(&needle))
                },
            )?,
            CompareOperator::Gt => lhs.data().block_unless_pruned(
                |r| r.might_contain_range(Bound::Excluded(&needle), Bound::Unbounded),
                |b| {
                    b.prune()
                        .might_contain_range(Bound::Excluded(&needle), Bound::Unbounded)
                },
            )?,
            CompareOperator::Gte => lhs.data().block_unless_pruned(
                |r| r.might_contain_range(Bound::Included(&needle), Bound::Unbounded),
                |b| {
                    b.prune()
                        .might_contain_range(Bound::Included(&needle), Bound::Unbounded)
                },
            )?,
        };

        let Some(block) = block else {
            let bits = match operator {
                CompareOperator::NotEq => BitBuffer::new_set(lhs.len()),
                _ => BitBuffer::new_unset(lhs.len()),
            };
            return Ok(Some(BoolArray::new(bits, validity).into_array()));
        };

        let mut words = Vec::new();
        let mut filter = block.filter();
        if let Some(sel) = sel_words {
            filter = filter.with_selection_mask(sel);
        }
        let res = match operator {
            CompareOperator::Eq => filter.eq(&needle, &mut words),
            CompareOperator::NotEq => filter.ne(&needle, &mut words),
            CompareOperator::Lt => filter.lt(&needle, &mut words),
            CompareOperator::Lte => filter.le(&needle, &mut words),
            CompareOperator::Gt => filter.gt(&needle, &mut words),
            CompareOperator::Gte => filter.ge(&needle, &mut words),
        };
        res.map_err(|e| vortex_err!("FRSE compare filter failed: {e}"))?;
        let bits = bitmap_to_bit_buffer(lhs, words);

        Ok(Some(BoolArray::new(bits, validity).into_array()))
    }
}
