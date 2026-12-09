// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;
use std::sync::Arc;

use frse::FrseBlock;
use frse::FrseBlockRef;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::bool::BoolArrayExt;
use vortex_array::arrays::varbinview::build_views::MAX_BUFFER_LEN;
use vortex_array::arrays::varbinview::build_views::build_views;
use vortex_array::validity::Validity;
use vortex_buffer::BitBuffer;
use vortex_buffer::BitBufferMut;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_functions::like::Like;
use vortex_functions::like::LikeKernel;
use vortex_functions::like::LikeOptions;

use crate::Frse;
use crate::compute::BlockSelectionMask;
use crate::compute::bitmap_to_bit_buffer;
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
        let Some(parsed) = Pattern::parse(pattern_str.as_bytes()) else {
            return Ok(None);
        };

        if options.case_insensitive && !parsed.is_ascii() {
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

        let matches = match parsed {
            Pattern::Any => BitBuffer::new_set(array.len()),
            Pattern::Equals(literal) => {
                run_direct_filter(array, DirectOp::Equals(&literal), options, sel_words)?
            }
            Pattern::StartsWith(literal) => {
                run_direct_filter(array, DirectOp::StartsWith(&literal), options, sel_words)?
            }
            Pattern::EndsWith(literal) => {
                run_direct_filter(array, DirectOp::EndsWith(&literal), options, sel_words)?
            }
            Pattern::Contains(literal) => {
                run_direct_filter(array, DirectOp::Contains(&literal), options, sel_words)?
            }
            Pattern::Complex(prefilters) => {
                let candidates = run_prefilter_chain(array, &prefilters, options, sel_words)?;
                let surviving = candidates.true_count();
                if surviving == 0 {
                    BitBuffer::new_unset(array.len())
                } else {
                    let slice_start = array.data().slice_start();
                    let mut surviving_indices = Vec::with_capacity(surviving);
                    let mut row_ids = Vec::with_capacity(surviving);
                    for idx in candidates.set_indices() {
                        surviving_indices.push(idx);
                        row_ids.push(
                            u32::try_from(slice_start + idx)
                                .map_err(|_| vortex_err!("FRSE row_id overflows u32"))?,
                        );
                    }

                    let block = array.data().block()?;
                    let mut out_bytes = Vec::new();
                    let mut offsets = Vec::new();
                    block
                        .decode()
                        .indices(&row_ids, &mut out_bytes, &mut offsets)
                        .map_err(|e| vortex_err!("FRSE like pre-filter decode failed: {e}"))?;
                    let lengths: Vec<u32> = offsets.windows(2).map(|w| w[1] - w[0]).collect();
                    let (buffers, views) =
                        build_views(0, MAX_BUFFER_LEN, ByteBuffer::from(out_bytes), &lengths);
                    // SAFETY: decoded slices are valid UTF-8 from the Frse UTF-8 array.
                    let subset = unsafe {
                        VarBinViewArray::new_unchecked(
                            views,
                            Arc::from(buffers),
                            array.dtype().as_nonnullable(),
                            Validity::NonNullable,
                        )
                    }
                    .into_array();

                    let mut sub_ctx = ctx.session().create_execution_ctx();
                    let subset_pattern =
                        ConstantArray::new(pattern_scalar.clone(), surviving).into_array();
                    let subset_matches = Like::try_new(
                        subset,
                        subset_pattern,
                        LikeOptions {
                            negated: false,
                            case_insensitive: options.case_insensitive,
                        },
                    )?
                    .into_array()
                    .execute::<BoolArray>(&mut sub_ctx)?;

                    let subset_bits = subset_matches.to_bit_buffer();
                    let mut full_bits = BitBufferMut::new_unset(array.len());
                    for (k, &logical_idx) in surviving_indices.iter().enumerate() {
                        if subset_bits.value(k) {
                            full_bits.set(logical_idx);
                        }
                    }
                    full_bits.freeze()
                }
            }
        };

        let matches = if options.negated { !matches } else { matches };
        Ok(Some(BoolArray::new(matches, validity).into_array()))
    }
}

#[derive(Clone, Copy)]
enum DirectOp<'a> {
    Equals(&'a [u8]),
    StartsWith(&'a [u8]),
    EndsWith(&'a [u8]),
    Contains(&'a [u8]),
}

fn run_block_filter(
    block: &FrseBlock,
    op: DirectOp<'_>,
    options: LikeOptions,
    sel_words: Option<&[u64]>,
    words: &mut Vec<u64>,
) -> VortexResult<()> {
    let mut filter = block.filter();
    if let Some(sel) = sel_words {
        filter = filter.with_selection_mask(sel);
    }
    let res = if options.case_insensitive {
        let filter = filter.ignore_ascii_case();
        match op {
            DirectOp::Equals(lit) => filter.eq(lit, words),
            DirectOp::StartsWith(lit) => filter.starts_with(lit, words),
            DirectOp::EndsWith(lit) => filter.ends_with(lit, words),
            DirectOp::Contains(lit) => filter.contains(lit, words),
        }
    } else {
        match op {
            DirectOp::Equals(lit) => filter.eq(lit, words),
            DirectOp::StartsWith(lit) => filter.starts_with(lit, words),
            DirectOp::EndsWith(lit) => filter.ends_with(lit, words),
            DirectOp::Contains(lit) => filter.contains(lit, words),
        }
    };
    res.map_err(|e| vortex_err!("FRSE like filter failed: {e}"))
}

fn run_direct_filter(
    array: ArrayView<'_, Frse>,
    op: DirectOp<'_>,
    options: LikeOptions,
    sel_words: Option<&[u64]>,
) -> VortexResult<BitBuffer> {
    let block = if !options.case_insensitive {
        match op {
            DirectOp::Equals(lit) => array
                .data()
                .block_unless_pruned(|r| r.might_contain(lit), |b| b.prune().might_contain(lit))?,
            DirectOp::StartsWith(lit) => array.data().block_unless_pruned(
                |r| r.might_contain_prefix(lit),
                |b| b.prune().might_contain_prefix(lit),
            )?,
            DirectOp::EndsWith(lit) | DirectOp::Contains(lit) => array.data().block_unless_pruned(
                |r| r.might_contain_substring(lit),
                |b| b.prune().might_contain_substring(lit),
            )?,
        }
    } else {
        Some(array.data().block()?)
    };

    let Some(block) = block else {
        return Ok(BitBuffer::new_unset(array.len()));
    };

    let mut words = Vec::new();
    run_block_filter(block, op, options, sel_words, &mut words)?;
    Ok(bitmap_to_bit_buffer(array, words))
}

/// Build a block-level selection bitmap with bits set strictly in `range`.
fn slice_mask_words(unsliced_n_rows: usize, range: Range<usize>) -> Vec<u64> {
    let word_count = unsliced_n_rows.div_ceil(64);
    let mut words = vec![0u64; word_count];
    if range.start >= range.end {
        return words;
    }
    let start_word = range.start / 64;
    let start_bit = range.start % 64;
    let end_word = (range.end - 1) / 64;
    let end_bit = (range.end - 1) % 64;

    if start_word == end_word {
        let width = end_bit - start_bit + 1;
        let mask = if width == 64 {
            u64::MAX
        } else {
            ((1u64 << width) - 1) << start_bit
        };
        words[start_word] = mask;
    } else {
        words[start_word] = u64::MAX << start_bit;
        for w in &mut words[start_word + 1..end_word] {
            *w = u64::MAX;
        }
        let end_mask = if end_bit == 63 {
            u64::MAX
        } else {
            (1u64 << (end_bit + 1)) - 1
        };
        words[end_word] = end_mask;
    }
    words
}

fn prefilter_might_match_ref(pf: &PreFilter, r: &FrseBlockRef<'_>) -> bool {
    match pf {
        PreFilter::StartsWith(lit) => r.might_contain_prefix(lit),
        PreFilter::EndsWith(lit) | PreFilter::Contains(lit) => r.might_contain_substring(lit),
    }
}

fn prefilter_might_match_block(pf: &PreFilter, b: &FrseBlock) -> bool {
    let pruner = b.prune();
    match pf {
        PreFilter::StartsWith(lit) => pruner.might_contain_prefix(lit),
        PreFilter::EndsWith(lit) | PreFilter::Contains(lit) => pruner.might_contain_substring(lit),
    }
}

/// Chain compressed-domain FRSE filters across all necessary literal segments of a complex
/// LIKE pattern, passing each stage's surviving row bitmap as the next stage's selection mask
/// and short-circuiting as soon as 0 rows survive.
fn run_prefilter_chain(
    array: ArrayView<'_, Frse>,
    prefilters: &[PreFilter],
    options: LikeOptions,
    sel_words: Option<&[u64]>,
) -> VortexResult<BitBuffer> {
    let block = if !options.case_insensitive {
        array.data().block_unless_pruned(
            |r| prefilters.iter().all(|pf| prefilter_might_match_ref(pf, r)),
            |b| {
                prefilters
                    .iter()
                    .all(|pf| prefilter_might_match_block(pf, b))
            },
        )?
    } else {
        Some(array.data().block()?)
    };

    let Some(block) = block else {
        return Ok(BitBuffer::new_unset(array.len()));
    };

    // Restrict sliced arrays to their logical range when no upstream selection mask is present,
    // so every filter stage skips mini-blocks outside the slice and zero-word short-circuiting is
    // exact for the slice.
    let slice_mask = (sel_words.is_none() && !array.data().is_unsliced())
        .then(|| slice_mask_words(array.data().unsliced_n_rows(), array.data().slice_range()));

    let mut current_words = Vec::new();
    let mut next_words = Vec::new();
    let mut has_current = false;

    for pf in prefilters {
        let mask = if has_current {
            Some(current_words.as_slice())
        } else {
            sel_words.or(slice_mask.as_deref())
        };
        run_block_filter(block, pf.as_direct_op(), options, mask, &mut next_words)?;
        if next_words.iter().all(|&w| w == 0) {
            return Ok(BitBuffer::new_unset(array.len()));
        }
        std::mem::swap(&mut current_words, &mut next_words);
        has_current = true;
    }

    Ok(bitmap_to_bit_buffer(array, current_words))
}

/// Guaranteed necessary literal condition extracted from a multi-wildcard or `_` LIKE pattern.
#[derive(Debug, PartialEq, Eq)]
enum PreFilter {
    StartsWith(Vec<u8>),
    EndsWith(Vec<u8>),
    Contains(Vec<u8>),
}

impl PreFilter {
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::StartsWith(lit) | Self::EndsWith(lit) | Self::Contains(lit) => lit,
        }
    }

    fn as_direct_op(&self) -> DirectOp<'_> {
        match self {
            Self::StartsWith(lit) => DirectOp::StartsWith(lit),
            Self::EndsWith(lit) => DirectOp::EndsWith(lit),
            Self::Contains(lit) => DirectOp::Contains(lit),
        }
    }

    fn is_ascii(&self) -> bool {
        self.as_bytes().is_ascii()
    }
}

/// SQL LIKE patterns answered directly by FRSE's compressed-domain filters or accelerated
/// via a chained sequence of literal-segment compressed-domain pre-filters.
#[derive(Debug, PartialEq, Eq)]
enum Pattern {
    /// Only `%`: every non-null value matches.
    Any,
    /// No wildcard: exact equality.
    Equals(Vec<u8>),
    /// `literal%`.
    StartsWith(Vec<u8>),
    /// `%literal`.
    EndsWith(Vec<u8>),
    /// `%literal%`.
    Contains(Vec<u8>),
    /// Multi-wildcard or `_` pattern with one or more ordered necessary literal pre-filters.
    Complex(Vec<PreFilter>),
}

impl Pattern {
    fn is_ascii(&self) -> bool {
        match self {
            Self::Any => true,
            Self::Equals(lit)
            | Self::StartsWith(lit)
            | Self::EndsWith(lit)
            | Self::Contains(lit) => lit.is_ascii(),
            Self::Complex(prefilters) => prefilters.iter().all(PreFilter::is_ascii),
        }
    }

    /// Parses `pattern` with SQL LIKE semantics (`%` matches any sequence, `_` matches one
    /// character, `\` escapes the next byte).
    ///
    /// Returns direct variants for single-literal patterns (`%`, `lit`, `lit%`, `%lit`, `%lit%`),
    /// `Complex(prefilters)` for multi-wildcard / `_` patterns with at least one non-empty literal
    /// segment (ordered anchored prefix/suffix first, then longest `Contains` segments), and `None`
    /// when no literal segment exists (e.g. `_`, `%_%`).
    fn parse(pattern: &[u8]) -> Option<Self> {
        let mut current = Vec::new();
        let mut segments: Vec<Vec<u8>> = Vec::new();
        let mut has_underscore = false;
        let mut saw_wildcard = false;
        let mut leading_wildcard = false;
        let mut trailing_wildcard = false;

        let mut bytes = pattern.iter().copied();
        while let Some(byte) = bytes.next() {
            match byte {
                b'%' | b'_' => {
                    if byte == b'_' {
                        has_underscore = true;
                    }
                    if !saw_wildcard && current.is_empty() {
                        leading_wildcard = true;
                    }
                    saw_wildcard = true;
                    trailing_wildcard = true;
                    if !current.is_empty() {
                        segments.push(std::mem::take(&mut current));
                    }
                }
                b'\\' => {
                    trailing_wildcard = false;
                    current.push(bytes.next().unwrap_or(b'\\'));
                }
                _ => {
                    trailing_wildcard = false;
                    current.push(byte);
                }
            }
        }
        if !current.is_empty() {
            segments.push(current);
        }

        if !has_underscore {
            if !saw_wildcard {
                let lit = segments.into_iter().next().unwrap_or_default();
                return Some(Self::Equals(lit));
            }
            if segments.is_empty() {
                return Some(Self::Any);
            }
            if segments.len() == 1 {
                let lit = segments.into_iter().next().unwrap_or_default();
                return Some(match (leading_wildcard, trailing_wildcard) {
                    (false, true) => Self::StartsWith(lit),
                    (true, false) => Self::EndsWith(lit),
                    (true, true) => Self::Contains(lit),
                    (false, false) => Self::Equals(lit),
                });
            }
        }

        if segments.is_empty() {
            return None;
        }

        let mut prefilters = Vec::with_capacity(segments.len());
        let mut middle_start = 0usize;
        let mut middle_end = segments.len();

        if !leading_wildcard {
            prefilters.push(PreFilter::StartsWith(std::mem::take(&mut segments[0])));
            middle_start = 1;
        }
        if !trailing_wildcard && middle_end > middle_start {
            middle_end -= 1;
            prefilters.push(PreFilter::EndsWith(std::mem::take(
                &mut segments[middle_end],
            )));
        }

        let mut contains: Vec<Vec<u8>> = Vec::with_capacity(middle_end - middle_start);
        for seg in &mut segments[middle_start..middle_end] {
            let lit = std::mem::take(seg);
            // Skip duplicate `Contains` literals and literals already implied by an anchored
            // `StartsWith` or `EndsWith` of the exact same bytes.
            let already_covered = prefilters.iter().any(|pf| pf.as_bytes() == lit.as_slice())
                || contains.iter().any(|existing| existing == &lit);
            if !already_covered {
                contains.push(lit);
            }
        }
        // Evaluate longest `Contains` segments first for maximum pruning selectivity.
        contains.sort_by_key(|a| std::cmp::Reverse(a.len()));
        prefilters.extend(contains.into_iter().map(PreFilter::Contains));

        Some(Self::Complex(prefilters))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pattern_parse_direct_and_multi_segment() {
        assert_eq!(Pattern::parse(b""), Some(Pattern::Equals(vec![])));
        assert_eq!(Pattern::parse(b"%"), Some(Pattern::Any));
        assert_eq!(Pattern::parse(b"%%%"), Some(Pattern::Any));
        assert_eq!(Pattern::parse(b"_"), None);
        assert_eq!(Pattern::parse(b"%_%"), None);
        assert_eq!(
            Pattern::parse(b"abc"),
            Some(Pattern::Equals(b"abc".to_vec()))
        );
        assert_eq!(
            Pattern::parse(b"abc%"),
            Some(Pattern::StartsWith(b"abc".to_vec()))
        );
        assert_eq!(
            Pattern::parse(b"%abc"),
            Some(Pattern::EndsWith(b"abc".to_vec()))
        );
        assert_eq!(
            Pattern::parse(b"%abc%"),
            Some(Pattern::Contains(b"abc".to_vec()))
        );

        // Multi-segment unanchored: longest Contains first.
        assert_eq!(
            Pattern::parse(b"%special%requests%"),
            Some(Pattern::Complex(vec![
                PreFilter::Contains(b"requests".to_vec()),
                PreFilter::Contains(b"special".to_vec()),
            ]))
        );

        // Anchored start + end + middle segments sorted by descending length.
        assert_eq!(
            Pattern::parse(b"pre%x%middle%suf"),
            Some(Pattern::Complex(vec![
                PreFilter::StartsWith(b"pre".to_vec()),
                PreFilter::EndsWith(b"suf".to_vec()),
                PreFilter::Contains(b"middle".to_vec()),
                PreFilter::Contains(b"x".to_vec()),
            ]))
        );

        // Underscore + multi-segment.
        assert_eq!(
            Pattern::parse(b"%a_bb%ccc%"),
            Some(Pattern::Complex(vec![
                PreFilter::Contains(b"ccc".to_vec()),
                PreFilter::Contains(b"bb".to_vec()),
                PreFilter::Contains(b"a".to_vec()),
            ]))
        );

        // Deduplication of redundant Contains segments, while keeping distinct StartsWith/EndsWith.
        assert_eq!(
            Pattern::parse(b"%foo%foo%"),
            Some(Pattern::Complex(vec![PreFilter::Contains(b"foo".to_vec())]))
        );
        assert_eq!(
            Pattern::parse(b"foo%foo%"),
            Some(Pattern::Complex(vec![PreFilter::StartsWith(
                b"foo".to_vec()
            )]))
        );
        assert_eq!(
            Pattern::parse(b"foo%foo"),
            Some(Pattern::Complex(vec![
                PreFilter::StartsWith(b"foo".to_vec()),
                PreFilter::EndsWith(b"foo".to_vec()),
            ]))
        );

        // Escaped wildcards and backslashes.
        assert_eq!(
            Pattern::parse(br"%100\%\_done\%"),
            Some(Pattern::EndsWith(b"100%_done%".to_vec()))
        );
        assert_eq!(
            Pattern::parse(br"%foo\%bar%baz\_"),
            Some(Pattern::Complex(vec![
                PreFilter::EndsWith(b"baz_".to_vec()),
                PreFilter::Contains(b"foo%bar".to_vec()),
            ]))
        );
        assert_eq!(
            Pattern::parse(br"%a\\b%c%"),
            Some(Pattern::Complex(vec![
                PreFilter::Contains(br"a\b".to_vec()),
                PreFilter::Contains(b"c".to_vec()),
            ]))
        );
    }

    #[test]
    fn test_slice_mask_words_boundaries() {
        assert_eq!(slice_mask_words(64, 0..64), vec![u64::MAX]);
        assert_eq!(slice_mask_words(64, 5..5), vec![0]);
        assert_eq!(slice_mask_words(64, 10..20), vec![((1u64 << 10) - 1) << 10]);
        assert_eq!(slice_mask_words(128, 63..65), vec![1u64 << 63, 1u64]);
        assert_eq!(slice_mask_words(128, 0..128), vec![u64::MAX, u64::MAX]);
        assert_eq!(
            slice_mask_words(192, 64..130),
            vec![0, u64::MAX, (1u64 << 2) - 1]
        );
    }
}
