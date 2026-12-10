// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::BoolArray;
use vortex_buffer::BitBuffer;
use vortex_error::VortexResult;
use vortex_functions::like::LikeKernel;
use vortex_functions::like::LikeOptions;

use crate::Frse;
use crate::compute::BlockSelectionMask;
use crate::compute::run_block_filter;
use crate::compute::selection_mask_for_block;

impl LikeKernel for Frse {
    fn like(
        array: ArrayView<'_, Self>,
        pattern: &ArrayRef,
        options: LikeOptions,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let Some(pattern_scalar) = pattern.as_constant() else {
            return Ok(None);
        };
        let Some(pattern_str) = pattern_scalar.as_utf8_opt().and_then(|s| s.value()) else {
            return Ok(None);
        };
        if options.case_insensitive && !pattern_str.is_ascii() {
            return Ok(None);
        }

        let validity = array
            .validity()?
            .union_nullability(pattern_scalar.dtype().nullability());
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
        let pattern_bytes = pattern_str.as_bytes();

        let block = if options.case_insensitive {
            // Vortex `ILIKE` uses Unicode case-folding (e.g. U+212A 'K' matches 'k'), which only
            // matches FRSE's ASCII case-insensitive filter when both pattern and haystack are pure
            // ASCII. Check the header bit via `FrseBlockRef` before materializing an unloaded block.
            match array.data().block_if_loaded() {
                Some(block) => {
                    if !block.is_ascii() {
                        return Ok(None);
                    }
                    Some(block)
                }
                None => {
                    let block_ref = array.data().block_ref()?;
                    if !block_ref.is_ascii() {
                        return Ok(None);
                    }
                    Some(array.data().block_from_ref(&block_ref)?)
                }
            }
        } else {
            array.data().block_unless_pruned(
                |r| r.might_contain_like(pattern_bytes),
                |b| b.might_contain_like(pattern_bytes),
            )?
        };

        let matches = match block {
            None => BitBuffer::new_unset(array.len()),
            Some(block) => run_block_filter(array, block, sel_words, "like", |filter, words| {
                if options.case_insensitive {
                    filter.like_ignore_ascii_case(pattern_bytes, words)
                } else {
                    filter.like(pattern_bytes, words)
                }
            })?,
        };

        let matches = if options.negated { !matches } else { matches };
        Ok(Some(BoolArray::new(matches, validity).into_array()))
    }
}
