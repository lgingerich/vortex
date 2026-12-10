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
use crate::compute::run_page_filter;
use crate::whole_dictionary::build_dictionary_values;

/// Evaluate Unicode `ILIKE` once over the `D` unique entries of a `WholeDictionary` FRSE block
/// and gather the resulting booleans across `array`'s logical slice when `0 < D < active_rows`.
fn try_whole_dictionary_like(
    array: ArrayView<'_, Frse>,
    active_rows: usize,
    pattern_scalar: &Scalar,
    options: LikeOptions,
    validity: Validity,
    ctx: &ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    let Some(wd) = array.data().whole_dictionary_for_len(active_rows, false) else {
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

/// Returns `true` when FRSE's byte-level ASCII case-insensitive `LIKE` is 100% equivalent to
/// Unicode `ILIKE` even on non-ASCII UTF-8 haystacks:
/// - `pattern` is pure ASCII (UTF-8 guarantees multi-byte codepoints never contain `0x00..=0x7F`),
/// - `pattern` contains no `_` wildcard (which matches one Unicode scalar value, not one byte),
/// - `pattern` contains no `k`/`K` or `s`/`S` (the only ASCII letters in Unicode simple
///   case-folding that fold to non-ASCII codepoints: `U+212A` 'K' and `U+017F` 'ſ').
fn ascii_ilike_is_unicode_exact(pattern: &str) -> bool {
    pattern.is_ascii()
        && !pattern
            .bytes()
            .any(|b| matches!(b, b'_' | b'k' | b'K' | b's' | b'S'))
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

        let pattern_bytes = pattern_str.as_bytes();

        let page = array.data().page();

        // Vortex `ILIKE` uses Unicode case-folding (e.g. U+212A 'K' matches 'k', U+017F 'ſ'
        // matches 's') and char-level `_` wildcards. Use FRSE's ASCII case-insensitive filter
        // whenever either the block is pure ASCII or the pattern is guaranteed Unicode-exact on
        // arbitrary UTF-8 haystacks; otherwise evaluate canonical Unicode `Like` once on the `D`
        // unique dictionary values when `D < array.len()`.
        if options.case_insensitive {
            let can_use_ascii_fast_path = pattern_str.is_ascii()
                && (page.is_ascii() || ascii_ilike_is_unicode_exact(pattern_str));
            if !can_use_ascii_fast_path {
                return try_whole_dictionary_like(
                    array,
                    array.len(),
                    pattern_scalar,
                    options,
                    validity,
                    ctx,
                );
            }
            let matches = run_page_filter(array, page, "like", |filter, words| {
                filter.ignore_ascii_case().like(pattern_bytes, words)
            })?;
            let matches = if options.negated { !matches } else { matches };
            return Ok(Some(BoolArray::new(matches, validity).into_array()));
        }

        let matches = if !page.prune().might_contain_like(pattern_bytes) {
            BitBuffer::new_unset(array.len())
        } else {
            run_page_filter(array, page, "like", |filter, words| {
                filter.like(pattern_bytes, words)
            })?
        };

        let matches = if options.negated { !matches } else { matches };
        Ok(Some(BoolArray::new(matches, validity).into_array()))
    }
}
