// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`ArrayPlugin`] implementation for [`Frse`].

use prost::Message;
use vortex_array::Array;
use vortex_array::ArrayDeserialization;
use vortex_array::ArrayId;
use vortex_array::ArrayParts;
use vortex_array::ArrayPlugin;
use vortex_array::ArrayRef;
use vortex_array::ArraySerialization;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::validity::Validity;
use vortex_array::vtable::validity_to_child;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use crate::Frse;
use crate::FrseData;
use crate::FrseMetadata;
use crate::FrseSlots;

impl ArrayPlugin for Frse {
    fn id(&self) -> ArrayId {
        VTable::id(self)
    }

    fn serialize(
        &self,
        array: &ArrayRef,
        _session: &VortexSession,
    ) -> VortexResult<Option<ArraySerialization>> {
        vortex_ensure_eq!(
            array.encoding_id(),
            ArrayPlugin::id(self),
            "Frse plugin cannot serialize an array of another encoding",
        );
        let array = array.as_::<Frse>();
        let metadata = FrseMetadata {
            unsliced_n_rows: array.unsliced_n_rows() as u64,
            slice_start: array.slice_start() as u64,
            slice_stop: array.slice_stop() as u64,
        }
        .encode_to_vec();
        Ok(Some(ArraySerialization::from_array(
            ArrayPlugin::id(self),
            array.array(),
            metadata,
        )))
    }

    fn deserialize(
        &self,
        parts: ArrayDeserialization<'_>,
        _session: &VortexSession,
    ) -> VortexResult<ArrayRef> {
        vortex_ensure_eq!(
            parts.serialized_id,
            ArrayPlugin::id(self),
            "Frse plugin does not recognize the serialized ID",
        );
        let ArrayDeserialization {
            dtype,
            len,
            metadata,
            buffers,
            children,
            ..
        } = parts;
        if buffers.len() != 1 {
            vortex_bail!("Expected 1 buffer for Frse, got {}", buffers.len());
        }
        let validity = match children.len() {
            0 => Validity::from(dtype.nullability()),
            1 => Validity::Array(children.get(0, &Validity::DTYPE, len)?),
            other => vortex_bail!("Expected 0 or 1 children for Frse, got {other}"),
        };

        let metadata = FrseMetadata::decode(metadata)?;
        let unsliced_n_rows = usize::try_from(metadata.unsliced_n_rows)
            .map_err(|_| vortex_err!("unsliced_n_rows {} overflows usize", metadata.unsliced_n_rows))?;
        let slice_start = usize::try_from(metadata.slice_start)
            .map_err(|_| vortex_err!("slice_start {} overflows usize", metadata.slice_start))?;
        let slice_stop = usize::try_from(metadata.slice_stop)
            .map_err(|_| vortex_err!("slice_stop {} overflows usize", metadata.slice_stop))?;
        vortex_ensure_eq!(
            slice_stop.saturating_sub(slice_start),
            len,
            "Frse metadata slice length does not match deserialized array length"
        );

        let data = FrseData::try_new(buffers[0].clone(), unsliced_n_rows, slice_start, slice_stop)?;
        let slots = FrseSlots {
            validity_child: validity_to_child(&validity, len),
        }
        .into_slots();
        Ok(Array::try_from_parts(ArrayParts::new(Frse, dtype.clone(), len, data, slots))?.into_array())
    }
}
