// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::IntoArray;
use vortex_array::scalar_fn::builtin::mask::MaskReduce;
use vortex_array::validity::Validity;
use vortex_error::VortexResult;

use crate::Frse;
use crate::FrseArrayExt;

impl MaskReduce for Frse {
    const VALIDITY_IS_METADATA_ONLY: bool = true;

    fn mask(array: ArrayView<'_, Self>, mask: &ArrayRef) -> VortexResult<Option<ArrayRef>> {
        let validity = array.array_validity().and(Validity::Array(mask.clone()))?;
        Ok(Some(
            Frse::try_new(array.dtype().as_nullable(), array.data().clone(), validity)?
                .into_array(),
        ))
    }
}
