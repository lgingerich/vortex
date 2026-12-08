// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::Range;

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::IntoArray;
use vortex_array::arrays::slice::SliceReduce;
use vortex_error::VortexResult;

use crate::Frse;
use crate::FrseArrayExt;

impl SliceReduce for Frse {
    fn slice(array: ArrayView<'_, Self>, range: Range<usize>) -> VortexResult<Option<ArrayRef>> {
        let sliced_data = array.data().with_slice(range.clone())?;
        let sliced_validity = array.array_validity().slice(range)?;
        Ok(Some(
            Frse::try_new(array.dtype().clone(), sliced_data, sliced_validity)?.into_array(),
        ))
    }
}
