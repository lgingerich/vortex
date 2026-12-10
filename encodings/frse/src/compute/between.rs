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
use vortex_functions::between::BetweenKernel;
use vortex_functions::between::BetweenOptions;
use vortex_functions::between::StrictComparison;

use crate::Frse;
use crate::compute::run_page_filter;
use crate::compute::scalar_bytes;

impl BetweenKernel for Frse {
    fn between(
        array: ArrayView<'_, Self>,
        lower: &ArrayRef,
        upper: &ArrayRef,
        options: &BetweenOptions,
        _ctx: &mut ExecutionCtx,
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

        let lower_bound = match options.lower_strict {
            StrictComparison::Strict => Bound::Excluded(lower_bytes.as_slice()),
            StrictComparison::NonStrict => Bound::Included(lower_bytes.as_slice()),
        };
        let upper_bound = match options.upper_strict {
            StrictComparison::Strict => Bound::Excluded(upper_bytes.as_slice()),
            StrictComparison::NonStrict => Bound::Included(upper_bytes.as_slice()),
        };

        let page = array.data().page();
        if !page.prune().might_contain_range(lower_bound, upper_bound) {
            return Ok(Some(
                BoolArray::new(BitBuffer::new_unset(array.len()), validity).into_array(),
            ));
        }

        let bits = run_page_filter(array, page, "between", |filter, words| {
            filter.between(lower_bound, upper_bound, words)
        })?;

        Ok(Some(BoolArray::new(bits, validity).into_array()))
    }
}
