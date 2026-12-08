// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::BoolArray;
use vortex_buffer::BitBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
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
                if !options.case_insensitive {
                    let block = match array.data().block_if_loaded() {
                        Some(block) => block,
                        None => {
                            let block_ref = array.data().block_ref()?;
                            if !block_ref.might_contain(&literal) {
                                let matches = if options.negated {
                                    BitBuffer::new_set(array.len())
                                } else {
                                    BitBuffer::new_unset(array.len())
                                };
                                return Ok(Some(BoolArray::new(matches, validity).into_array()));
                            }
                            array.data().block_from_ref(&block_ref)?
                        }
                    };
                    if !block.prune().might_contain(&literal) {
                        BitBuffer::new_unset(array.len())
                    } else {
                        let mut words = Vec::new();
                        block
                            .filter()
                            .with_optional_selection_mask(sel_words)
                            .eq(&literal, &mut words)
                            .map_err(|e| vortex_err!("FRSE like eq filter failed: {e}"))?;
                        bitmap_to_bit_buffer(array, words)
                    }
                } else {
                    let block = array.data().block()?;
                    let mut words = Vec::new();
                    block
                        .filter()
                        .with_optional_selection_mask(sel_words)
                        .ignore_ascii_case()
                        .eq(&literal, &mut words)
                        .map_err(|e| vortex_err!("FRSE like eq filter failed: {e}"))?;
                    bitmap_to_bit_buffer(array, words)
                }
            }
            Pattern::StartsWith(literal) => {
                if !options.case_insensitive {
                    let block = match array.data().block_if_loaded() {
                        Some(block) => block,
                        None => {
                            let block_ref = array.data().block_ref()?;
                            if !block_ref.might_contain_prefix(&literal) {
                                let matches = if options.negated {
                                    BitBuffer::new_set(array.len())
                                } else {
                                    BitBuffer::new_unset(array.len())
                                };
                                return Ok(Some(BoolArray::new(matches, validity).into_array()));
                            }
                            array.data().block_from_ref(&block_ref)?
                        }
                    };
                    if !block.prune().might_contain_prefix(&literal) {
                        BitBuffer::new_unset(array.len())
                    } else {
                        let mut words = Vec::new();
                        block
                            .filter()
                            .with_optional_selection_mask(sel_words)
                            .starts_with(&literal, &mut words)
                            .map_err(|e| vortex_err!("FRSE like starts_with filter failed: {e}"))?;
                        bitmap_to_bit_buffer(array, words)
                    }
                } else {
                    let block = array.data().block()?;
                    let mut words = Vec::new();
                    block
                        .filter()
                        .with_optional_selection_mask(sel_words)
                        .ignore_ascii_case()
                        .starts_with(&literal, &mut words)
                        .map_err(|e| vortex_err!("FRSE like starts_with filter failed: {e}"))?;
                    bitmap_to_bit_buffer(array, words)
                }
            }
            Pattern::EndsWith(literal) => {
                let block = array.data().block()?;
                let mut words = Vec::new();
                let filter = block.filter().with_optional_selection_mask(sel_words);
                let res = if options.case_insensitive {
                    filter.ignore_ascii_case().ends_with(&literal, &mut words)
                } else {
                    filter.ends_with(&literal, &mut words)
                };
                res.map_err(|e| vortex_err!("FRSE like ends_with filter failed: {e}"))?;
                bitmap_to_bit_buffer(array, words)
            }
            Pattern::Contains(literal) => {
                if !options.case_insensitive {
                    let block = match array.data().block_if_loaded() {
                        Some(block) => block,
                        None => {
                            let block_ref = array.data().block_ref()?;
                            if !block_ref.might_contain_substring(&literal) {
                                let matches = if options.negated {
                                    BitBuffer::new_set(array.len())
                                } else {
                                    BitBuffer::new_unset(array.len())
                                };
                                return Ok(Some(BoolArray::new(matches, validity).into_array()));
                            }
                            array.data().block_from_ref(&block_ref)?
                        }
                    };
                    if !block.prune().might_contain_substring(&literal) {
                        BitBuffer::new_unset(array.len())
                    } else {
                        let mut words = Vec::new();
                        block
                            .filter()
                            .with_optional_selection_mask(sel_words)
                            .contains(&literal, &mut words)
                            .map_err(|e| vortex_err!("FRSE like contains filter failed: {e}"))?;
                        bitmap_to_bit_buffer(array, words)
                    }
                } else {
                    let block = array.data().block()?;
                    let mut words = Vec::new();
                    block
                        .filter()
                        .with_optional_selection_mask(sel_words)
                        .ignore_ascii_case()
                        .contains(&literal, &mut words)
                        .map_err(|e| vortex_err!("FRSE like contains filter failed: {e}"))?;
                    bitmap_to_bit_buffer(array, words)
                }
            }
        };

        let matches = if options.negated { !matches } else { matches };
        Ok(Some(BoolArray::new(matches, validity).into_array()))
    }
}

/// SQL LIKE patterns answered directly by FRSE's compressed-domain filters.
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
}

impl Pattern {
    fn is_ascii(&self) -> bool {
        match self {
            Self::Any => true,
            Self::Equals(lit)
            | Self::StartsWith(lit)
            | Self::EndsWith(lit)
            | Self::Contains(lit) => lit.is_ascii(),
        }
    }

    /// Parses `pattern` with SQL LIKE semantics (`%` matches any sequence, `_` matches one
    /// character, `\` escapes the next byte). Returns `None` for patterns with `_` or multiple
    /// separated literals.
    fn parse(pattern: &[u8]) -> Option<Self> {
        let mut literal = Vec::with_capacity(pattern.len());
        let mut leading = false;
        let mut trailing = false;
        let mut bytes = pattern.iter().copied();
        while let Some(byte) = bytes.next() {
            match byte {
                b'%' if literal.is_empty() => leading = true,
                b'%' => trailing = true,
                b'_' => return None,
                _ if trailing => return None,
                b'\\' => literal.push(bytes.next().unwrap_or(b'\\')),
                _ => literal.push(byte),
            }
        }
        match (leading, trailing) {
            (false, false) => Some(Self::Equals(literal)),
            (false, true) => Some(Self::StartsWith(literal)),
            (true, true) => Some(Self::Contains(literal)),
            (true, false) if literal.is_empty() => Some(Self::Any),
            (true, false) => Some(Self::EndsWith(literal)),
        }
    }
}
