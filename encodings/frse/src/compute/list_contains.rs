// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::Constant;
use vortex_array::dtype::DType;
use vortex_buffer::BitBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_functions::list_contains::ListContainsElementKernel;
use vortex_functions::list_contains::MembershipOptions;
use vortex_functions::list_contains::PreparedSet;
use vortex_functions::list_contains::PreparedSetData;

use crate::Frse;
use crate::compute::BlockSelectionMask;
use crate::compute::bitmap_to_bit_buffer;
use crate::compute::scalar_bytes;
use crate::compute::selection_mask_for_block;

impl ListContainsElementKernel for Frse {
    fn list_contains(
        list: &ArrayRef,
        element: ArrayView<'_, Self>,
        options: &MembershipOptions,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let prepared = PreparedSet::set_of(list);
        let Some(list_scalar) = prepared.map(PreparedSetData::list).or_else(|| {
            list.as_opt::<Constant>()
                .map(|constant| constant.data().scalar())
        }) else {
            return Ok(None);
        };

        let DType::List(member_dtype, _) = list_scalar.dtype() else {
            return Ok(None);
        };
        if !member_dtype.eq_ignore_nullability(element.dtype()) {
            return Ok(None);
        }

        let Some(list_elements) = list_scalar.as_list().elements() else {
            // Null list scalar: let default execution produce an all-null constant array.
            return Ok(None);
        };

        let is_empty_list = list_elements.is_empty();
        let mut has_null_element = false;
        let mut needles_owned: Vec<Vec<u8>> = Vec::with_capacity(list_elements.len());
        for elem in &list_elements {
            if elem.is_null() {
                has_null_element = true;
            } else if let Some(bytes) = scalar_bytes(elem) {
                needles_owned.push(bytes);
            } else {
                return Ok(None);
            }
        }

        let needle_validity = element.validity()?;
        if element.is_empty() {
            return options
                .result_from_bits(
                    BitBuffer::empty(),
                    needle_validity,
                    list_scalar.dtype(),
                    element.dtype(),
                    is_empty_list,
                    has_null_element,
                )
                .map(Some);
        }

        if needles_owned.is_empty() {
            return options
                .all_false_result(
                    element.len(),
                    needle_validity,
                    list_scalar.dtype(),
                    element.dtype(),
                    is_empty_list,
                    has_null_element,
                )
                .map(Some);
        }

        let sel_mask = selection_mask_for_block(element, ctx);
        if matches!(sel_mask, BlockSelectionMask::AllFalse) {
            return options
                .result_from_bits(
                    BitBuffer::new_unset(element.len()),
                    needle_validity,
                    list_scalar.dtype(),
                    element.dtype(),
                    is_empty_list,
                    has_null_element,
                )
                .map(Some);
        }
        let sel_words = sel_mask.as_words();

        let needle_slices: Vec<&[u8]> = needles_owned.iter().map(Vec::as_slice).collect();
        let Some(block) = element.data().block_unless_pruned(
            |r| needle_slices.iter().any(|n| r.might_contain(n)),
            |b| {
                let pruner = b.prune();
                needle_slices.iter().any(|n| pruner.might_contain(n))
            },
        )?
        else {
            return options
                .all_false_result(
                    element.len(),
                    needle_validity,
                    list_scalar.dtype(),
                    element.dtype(),
                    is_empty_list,
                    has_null_element,
                )
                .map(Some);
        };

        let mut words = Vec::new();
        let mut filter = block.filter();
        if let Some(sel) = sel_words {
            filter = filter.with_selection_mask(sel);
        }
        filter
            .in_values(&needle_slices, &mut words)
            .map_err(|e| vortex_err!("FRSE in_values filter failed: {e}"))?;
        let bits = bitmap_to_bit_buffer(element, words);

        options
            .result_from_bits(
                bits,
                needle_validity,
                list_scalar.dtype(),
                element.dtype(),
                is_empty_list,
                has_null_element,
            )
            .map(Some)
    }
}
