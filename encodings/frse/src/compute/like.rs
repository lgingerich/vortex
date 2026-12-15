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
use crate::compute::run_page_filter;

/// Returns `true` when FRSE's byte-level ASCII case-insensitive `LIKE` is 100% equivalent to
/// Unicode `ILIKE` on `page`:
/// - `pattern` is pure ASCII (UTF-8 guarantees multi-byte codepoints never contain `0x00..=0x7F`),
/// - `pattern` contains no `_` wildcard (which matches one Unicode scalar value, not one byte),
/// - if `page` is non-ASCII, neither of the two non-ASCII codepoints that Unicode simple
///   case-folding maps to ASCII letters can appear in `page` when referenced by `pattern`:
///   `U+212A` 'K' (`[0xE2, 0x84, 0xAA]` -> `k`/`K`) and `U+017F` 'ſ' (`[0xC5, 0xBF]` -> `s`/`S`).
fn ascii_ilike_is_unicode_exact(pattern: &str, page: frse::FrsePage<'_>) -> bool {
    if !pattern.is_ascii() {
        return false;
    }
    if page.is_ascii() {
        return true;
    }
    let mut has_k = false;
    let mut has_s = false;
    for b in pattern.bytes() {
        match b {
            b'_' => return false,
            b'k' | b'K' => has_k = true,
            b's' | b'S' => has_s = true,
            _ => {}
        }
    }
    let prune = page.prune();
    if has_k && prune.might_contain(b"\xE2\x84\xAA") {
        return false;
    }
    if has_s && prune.might_contain(b"\xC5\xBF") {
        return false;
    }
    true
}

impl LikeKernel for Frse {
    fn like(
        array: ArrayView<'_, Self>,
        pattern: &ArrayRef,
        options: LikeOptions,
        _ctx: &mut ExecutionCtx,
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
        // arbitrary UTF-8 haystacks; otherwise let Vortex fall back to canonical Unicode `Like`.
        if options.case_insensitive {
            if !ascii_ilike_is_unicode_exact(pattern_str, page) {
                return Ok(None);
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
