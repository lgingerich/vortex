// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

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
            Pattern::Complex(prefilter) => {
                let op = match &prefilter {
                    PreFilter::StartsWith(lit) => DirectOp::StartsWith(lit),
                    PreFilter::EndsWith(lit) => DirectOp::EndsWith(lit),
                    PreFilter::Contains(lit) => DirectOp::Contains(lit),
                };
                let candidates = run_direct_filter(array, op, options, sel_words)?;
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

enum DirectOp<'a> {
    Equals(&'a [u8]),
    StartsWith(&'a [u8]),
    EndsWith(&'a [u8]),
    Contains(&'a [u8]),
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
            DirectOp::Contains(lit) => array.data().block_unless_pruned(
                |r| r.might_contain_substring(lit),
                |b| b.prune().might_contain_substring(lit),
            )?,
            DirectOp::EndsWith(_) => Some(array.data().block()?),
        }
    } else {
        Some(array.data().block()?)
    };

    let Some(block) = block else {
        return Ok(BitBuffer::new_unset(array.len()));
    };

    let mut words = Vec::new();
    let filter = block.filter().with_optional_selection_mask(sel_words);
    let res = if options.case_insensitive {
        let filter = filter.ignore_ascii_case();
        match op {
            DirectOp::Equals(lit) => filter.eq(lit, &mut words),
            DirectOp::StartsWith(lit) => filter.starts_with(lit, &mut words),
            DirectOp::EndsWith(lit) => filter.ends_with(lit, &mut words),
            DirectOp::Contains(lit) => filter.contains(lit, &mut words),
        }
    } else {
        match op {
            DirectOp::Equals(lit) => filter.eq(lit, &mut words),
            DirectOp::StartsWith(lit) => filter.starts_with(lit, &mut words),
            DirectOp::EndsWith(lit) => filter.ends_with(lit, &mut words),
            DirectOp::Contains(lit) => filter.contains(lit, &mut words),
        }
    };
    res.map_err(|e| vortex_err!("FRSE like filter failed: {e}"))?;
    Ok(bitmap_to_bit_buffer(array, words))
}

/// Guaranteed necessary literal condition extracted from a multi-wildcard or `_` LIKE pattern.
#[derive(Debug, PartialEq, Eq)]
enum PreFilter {
    StartsWith(Vec<u8>),
    EndsWith(Vec<u8>),
    Contains(Vec<u8>),
}

impl PreFilter {
    fn is_ascii(&self) -> bool {
        match self {
            Self::StartsWith(lit) | Self::EndsWith(lit) | Self::Contains(lit) => lit.is_ascii(),
        }
    }
}

/// SQL LIKE patterns answered directly by FRSE's compressed-domain filters or accelerated
/// via a literal-segment compressed-domain pre-filter.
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
    /// Multi-wildcard or `_` pattern with a guaranteed necessary literal pre-filter.
    Complex(PreFilter),
}

impl Pattern {
    fn is_ascii(&self) -> bool {
        match self {
            Self::Any => true,
            Self::Equals(lit)
            | Self::StartsWith(lit)
            | Self::EndsWith(lit)
            | Self::Contains(lit) => lit.is_ascii(),
            Self::Complex(prefilter) => prefilter.is_ascii(),
        }
    }

    /// Parses `pattern` with SQL LIKE semantics (`%` matches any sequence, `_` matches one
    /// character, `\` escapes the next byte).
    ///
    /// Returns direct variants for single-literal patterns (`%`, `lit`, `lit%`, `%lit`, `%lit%`),
    /// `Complex(prefilter)` for multi-wildcard / `_` patterns with at least one non-empty literal
    /// segment, and `None` when no literal segment exists (e.g. `_`, `%_%`).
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

        let longest_len = segments.iter().map(Vec::len).max().unwrap_or(0);
        if !leading_wildcard
            && let Some(first) = segments.first()
            && (first.len() >= 2 || first.len() == longest_len)
        {
            return Some(Self::Complex(PreFilter::StartsWith(first.clone())));
        }
        if !trailing_wildcard
            && let Some(last) = segments.last()
            && last.len() >= 2
            && last.len() == longest_len
        {
            return Some(Self::Complex(PreFilter::EndsWith(last.clone())));
        }
        let longest = segments
            .into_iter()
            .max_by_key(Vec::len)
            .unwrap_or_default();
        Some(Self::Complex(PreFilter::Contains(longest)))
    }
}
