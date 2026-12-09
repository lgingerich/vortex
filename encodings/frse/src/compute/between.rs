// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Bound;

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::BoolArray;
use vortex_buffer::BitBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_functions::between::BetweenKernel;
use vortex_functions::between::BetweenOptions;
use vortex_functions::between::StrictComparison;

use crate::Frse;
use crate::compute::BlockSelectionMask;
use crate::compute::bitmap_to_bit_buffer;
use crate::compute::scalar_bytes;
use crate::compute::selection_mask_for_block;

impl BetweenKernel for Frse {
    fn between(
        array: ArrayView<'_, Self>,
        lower: &ArrayRef,
        upper: &ArrayRef,
        options: &BetweenOptions,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let (Some(lower_const), Some(upper_const)) = (lower.as_constant(), upper.as_constant())
        else {
            return Ok(None);
        };
        let (Some(lower_bytes), Some(upper_bytes)) =
            (scalar_bytes(lower_const), scalar_bytes(upper_const))
        else {
            return Ok(None);
        };

        let validity = array
            .validity()?
            .union_nullability(lower_const.dtype().nullability())
            .union_nullability(upper_const.dtype().nullability());
        if array.is_empty() {
            return Ok(Some(
                BoolArray::new(BitBuffer::empty(), validity).into_array(),
            ));
        }

        let sel_mask = selection_mask_for_block(array, ctx);
        if matches!(sel_mask, BlockSelectionMask::AllFalse) {
            return Ok(Some(
                BoolArray::new(BitBuffer::new_unset(array.len()), validity).into_array(),
            ));
        }
        let sel_words = sel_mask.as_words();

        let lower_bound = match options.lower_strict {
            StrictComparison::Strict => Bound::Excluded(lower_bytes.as_slice()),
            StrictComparison::NonStrict => Bound::Included(lower_bytes.as_slice()),
        };
        let upper_bound = match options.upper_strict {
            StrictComparison::Strict => Bound::Excluded(upper_bytes.as_slice()),
            StrictComparison::NonStrict => Bound::Included(upper_bytes.as_slice()),
        };

        let Some(block) = array.data().block_unless_pruned(
            |r| r.might_contain_range(lower_bound, upper_bound),
            |b| b.prune().might_contain_range(lower_bound, upper_bound),
        )?
        else {
            return Ok(Some(
                BoolArray::new(BitBuffer::new_unset(array.len()), validity).into_array(),
            ));
        };

        let mut words = Vec::new();
        let mut filter = block.filter();
        if let Some(sel) = sel_words {
            filter = filter.with_selection_mask(sel);
        }
        filter
            .between(lower_bound, upper_bound, &mut words)
            .map_err(|e| vortex_err!("FRSE between filter failed: {e}"))?;
        let bits = bitmap_to_bit_buffer(array, words);

        Ok(Some(BoolArray::new(bits, validity).into_array()))
    }
}
