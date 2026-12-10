// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::ControlFlow;

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::bool::BoolArrayExt;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_buffer::BitBuffer;
use vortex_buffer::BitBufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_functions::like::Like;
use vortex_functions::like::LikeKernel;
use vortex_functions::like::LikeOptions;

use crate::Frse;
use crate::compute::BlockSelectionMask;
use crate::compute::run_block_filter;
use crate::compute::selection_mask_for_block;
use crate::whole_dictionary::build_dictionary_values;

/// Evaluate Unicode `ILIKE` once over the `D` unique entries of a `WholeDictionary` FRSE block
/// and gather the resulting booleans across `array`'s logical slice when `0 < D < active_rows`.
fn try_whole_dictionary_like(
    array: ArrayView<'_, Frse>,
    block: &frse::FrseBlock,
    active_rows: usize,
    pattern_scalar: &Scalar,
    options: LikeOptions,
    validity: Validity,
    ctx: &ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    let Some(wd) = array
        .data()
        .whole_dictionary_for_len(block, active_rows, false)
    else {
        return Ok(None);
    };
    let dict_len = wd.dictionary_count() as usize;
    let dict_values = build_dictionary_values(array.data(), wd, array.dtype())?;
    let dict_pattern = ConstantArray::new(pattern_scalar.clone(), dict_len).into_array();
    let mut sub_ctx = ctx.session().create_execution_ctx();
    let dict_matches = Like::try_new(dict_values, dict_pattern, options)?
        .into_array()
        .execute::<BoolArray>(&mut sub_ctx)?;
    let dict_bits = dict_matches.to_bit_buffer();

    let mut out = BitBufferMut::with_capacity(array.len());
    let ControlFlow::Continue(()) = wd
        .try_for_each_id_chunk(array.data().slice_u32_range()?, |ids| {
            for &id in ids {
                out.append(dict_bits.value(id as usize));
            }
            ControlFlow::<std::convert::Infallible>::Continue(())
        })
        .map_err(|e| vortex_err!("FRSE WholeDictionary like gather failed: {e}"))?;
    Ok(Some(BoolArray::new(out.freeze(), validity).into_array()))
}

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
        let active_rows = match sel_words {
            Some(words) => words.iter().map(|w| w.count_ones() as usize).sum(),
            None => array.len(),
        };
        let pattern_bytes = pattern_str.as_bytes();

        // Vortex `ILIKE` uses Unicode case-folding (e.g. U+212A 'K' matches 'k'), which only
        // matches FRSE's ASCII case-insensitive filter when both pattern and haystack are pure
        // ASCII. On non-ASCII `WholeDictionary` blocks, evaluate canonical Unicode `Like` once on
        // the `D` unique dictionary values when `D < active_rows`.
        if options.case_insensitive {
            let block = array.data().block()?;
            if !pattern_str.is_ascii() || !block.is_ascii() {
                return try_whole_dictionary_like(
                    array,
                    block,
                    active_rows,
                    pattern_scalar,
                    options,
                    validity,
                    ctx,
                );
            }
            let matches = run_block_filter(array, block, sel_words, "like", |filter, words| {
                filter.like_ignore_ascii_case(pattern_bytes, words)
            })?;
            let matches = if options.negated { !matches } else { matches };
            return Ok(Some(BoolArray::new(matches, validity).into_array()));
        }

        let block = array.data().block_unless_pruned(
            |r| r.might_contain_like(pattern_bytes),
            |b| b.might_contain_like(pattern_bytes),
        )?;

        let matches = match block {
            None => BitBuffer::new_unset(array.len()),
            Some(block) => run_block_filter(array, block, sel_words, "like", |filter, words| {
                filter.like(pattern_bytes, words)
            })?,
        };

        let matches = if options.negated { !matches } else { matches };
        Ok(Some(BoolArray::new(matches, validity).into_array()))
    }
}
