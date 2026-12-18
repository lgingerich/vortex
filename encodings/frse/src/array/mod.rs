// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Debug;
use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hash;
use std::hash::Hasher;
use std::ops::Range;

use frse::FrseBuf;
use frse::FrsePage;
use vortex_array::Array;
use vortex_array::ArrayEq;
use vortex_array::ArrayHash;
use vortex_array::ArrayId;
use vortex_array::ArrayParts;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::EqMode;
use vortex_array::ExecutionCtx;
use vortex_array::ExecutionResult;
use vortex_array::TypedArrayRef;
use vortex_array::array_slots;
use vortex_array::arrays::varbinview::build_views::MAX_BUFFER_LEN;
use vortex_array::buffer::BufferHandle;
use vortex_array::builders::ArrayBuilder;
use vortex_array::builders::VarBinBuilder;
use vortex_array::builders::VarBinViewBuilder;
use vortex_array::dtype::DType;
use vortex_array::dtype::OffsetBuilderPType;
use vortex_array::match_each_varbin_builder;
use vortex_array::require_validity;
use vortex_array::validity::Validity;
use vortex_array::vtable::VTable;
use vortex_array::vtable::ValidityVTable;
use vortex_array::vtable::child_to_validity;
use vortex_array::vtable::validity_to_child;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_session::registry::CachedId;

use crate::canonical::build_dict_views;
use crate::canonical::canonicalize_frse;
use crate::canonical::decode_frse_slice;
use crate::canonical::u128_vec_to_views;

mod plugin;

/// An [`Frse`]-encoded Vortex array.
pub type FrseArray = Array<Frse>;

/// Wire-format metadata persisted alongside the serialized FRSE block buffer.
#[derive(Clone, prost::Message)]
pub struct FrseMetadata {
    /// Inclusive logical slice start into the underlying FRSE block.
    #[prost(uint32, tag = "1")]
    pub(crate) slice_start: u32,
    /// Exclusive logical slice stop into the underlying FRSE block.
    #[prost(uint32, tag = "2")]
    pub(crate) slice_stop: u32,
}

#[array_slots(Frse)]
pub struct FrseSlots {
    /// Optional validity child for the logical array rows (`slice_start..slice_stop`).
    #[slot(0)]
    pub validity_child: Option<ArrayRef>,
}

/// Non-child data for an [`Frse`]-encoded array.
///
/// Buffer 0 holds the self-describing 80-byte directory-indexed `FRSE` (`version = 1`) wire
/// block. Its layout is validated once in `O(1)` into an [`FrseBuf<ByteBuffer>`] so every decode,
/// prune, and filter query borrows a zero-copy [`FrsePage<'_>`] with zero allocations.
#[derive(Clone)]
pub struct FrseData {
    /// The serialized FRSE wire block (buffer 0).
    wire_bytes: BufferHandle,
    /// Pre-validated zero-copy [`FrseBuf`] sharing the host [`ByteBuffer`] of `wire_bytes`.
    page: FrseBuf<ByteBuffer>,
    /// Total rows in the underlying FRSE block.
    unsliced_n_rows: u32,
    /// Logical slice start (inclusive).
    slice_start: u32,
    /// Logical slice stop (exclusive).
    slice_stop: u32,
}

impl FrseData {
    /// Create [`FrseData`] from a serialized wire buffer and slice bounds.
    pub fn try_new(
        wire_bytes: BufferHandle,
        slice_start: u32,
        slice_stop: u32,
    ) -> VortexResult<Self> {
        let page = FrseBuf::open_trusted(wire_bytes.as_host().clone())
            .map_err(|e| vortex_err!("Invalid FRSE block: {e}"))?;
        let unsliced_n_rows = page.as_page().row_count();
        vortex_ensure!(
            slice_start <= slice_stop && slice_stop <= unsliced_n_rows,
            "Invalid FRSE slice bounds {slice_start}..{slice_stop} for block with {unsliced_n_rows} rows"
        );
        Ok(Self {
            wire_bytes,
            page,
            unsliced_n_rows,
            slice_start,
            slice_stop,
        })
    }

    /// Create unsliced [`FrseData`] from a serialized `FRSE` wire buffer.
    pub fn from_buf(wire_bytes: BufferHandle) -> VortexResult<Self> {
        let page = FrseBuf::open_trusted(wire_bytes.as_host().clone())
            .map_err(|e| vortex_err!("Invalid FRSE block: {e}"))?;
        let unsliced_n_rows = page.as_page().row_count();
        Ok(Self {
            wire_bytes,
            page,
            unsliced_n_rows,
            slice_start: 0,
            slice_stop: unsliced_n_rows,
        })
    }

    /// Return a logically sliced view sharing the wire buffer.
    pub fn with_slice(&self, range: Range<usize>) -> VortexResult<Self> {
        let len = (self.slice_stop - self.slice_start) as usize;
        vortex_ensure!(
            range.start <= range.end && range.end <= len,
            "FRSE slice {}..{} out of bounds for len {len}",
            range.start,
            range.end
        );
        #[expect(
            clippy::cast_possible_truncation,
            reason = "range.start <= range.end <= len <= u32::MAX"
        )]
        let (start, end) = (
            self.slice_start + range.start as u32,
            self.slice_start + range.end as u32,
        );
        Ok(Self {
            wire_bytes: self.wire_bytes.clone(),
            page: self.page.clone(),
            unsliced_n_rows: self.unsliced_n_rows,
            slice_start: start,
            slice_stop: end,
        })
    }

    /// Borrow the zero-copy [`FrsePage`] view over `wire_bytes` in `O(1)` time with zero
    /// allocations.
    #[inline]
    pub fn page(&self) -> FrsePage<'_> {
        self.page.as_page()
    }

    /// The serialized FRSE wire bytes as a host [`ByteBuffer`].
    pub fn wire_bytes(&self) -> &ByteBuffer {
        self.wire_bytes.as_host()
    }

    /// The [`BufferHandle`] holding the FRSE wire bytes (buffer 0).
    pub fn wire_bytes_handle(&self) -> &BufferHandle {
        &self.wire_bytes
    }

    /// Fixed per-block wire overhead in bytes (header/directory, optional checksum, symbol table,
    /// and radix alphabet/skeleton metadata) that does not grow with the number of rows.
    pub fn fixed_overhead_bytes(&self) -> u64 {
        self.page().fixed_overhead_bytes() as u64
    }

    /// Total rows in the underlying unsliced FRSE block.
    pub fn unsliced_n_rows(&self) -> u32 {
        self.unsliced_n_rows
    }

    /// Logical slice start (inclusive).
    pub fn slice_start(&self) -> u32 {
        self.slice_start
    }

    /// Logical slice stop (exclusive).
    pub fn slice_stop(&self) -> u32 {
        self.slice_stop
    }

    /// Logical row range in the underlying FRSE block.
    pub fn slice_range(&self) -> Range<usize> {
        self.slice_start as usize..self.slice_stop as usize
    }

    /// Logical row range in the underlying FRSE block as `Range<u32>`.
    #[inline]
    pub(crate) fn slice_u32_range(&self) -> Range<u32> {
        self.slice_start..self.slice_stop
    }

    /// Whether this array covers the full underlying FRSE block.
    pub fn is_unsliced(&self) -> bool {
        self.slice_start == 0 && self.slice_stop == self.unsliced_n_rows
    }
}

impl Display for FrseData {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "wire_bytes: {}, rows: {}..{}/{}",
            self.wire_bytes.len(),
            self.slice_start,
            self.slice_stop,
            self.unsliced_n_rows
        )
    }
}

impl Debug for FrseData {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FrseData")
            .field("wire_bytes_len", &self.wire_bytes.len())
            .field("unsliced_n_rows", &self.unsliced_n_rows)
            .field("slice_start", &self.slice_start)
            .field("slice_stop", &self.slice_stop)
            .finish()
    }
}

impl ArrayHash for FrseData {
    fn array_hash<H: Hasher>(&self, state: &mut H, accuracy: EqMode) {
        self.wire_bytes.as_host().array_hash(state, accuracy);
        self.unsliced_n_rows.hash(state);
        self.slice_start.hash(state);
        self.slice_stop.hash(state);
    }
}

impl ArrayEq for FrseData {
    fn array_eq(&self, other: &Self, accuracy: EqMode) -> bool {
        self.unsliced_n_rows == other.unsliced_n_rows
            && self.slice_start == other.slice_start
            && self.slice_stop == other.slice_stop
            && self
                .wire_bytes
                .as_host()
                .array_eq(other.wire_bytes.as_host(), accuracy)
    }
}

/// Zero-sized VTable marker for the FRSE encoding.
#[derive(Clone, Debug)]
pub struct Frse;

impl Frse {
    /// Build an [`FrseArray`] from validated [`FrseData`] and [`Validity`].
    pub fn try_new(dtype: DType, data: FrseData, validity: Validity) -> VortexResult<FrseArray> {
        let len = (data.slice_stop - data.slice_start) as usize;
        validate_parts(&dtype, &data, len)?;
        let slots = FrseSlots {
            validity_child: validity_to_child(&validity, len),
        }
        .into_slots();
        Array::try_from_parts(ArrayParts::new(Frse, dtype, len, data, slots))
    }
}

fn validate_parts(dtype: &DType, data: &FrseData, len: usize) -> VortexResult<()> {
    vortex_ensure!(
        matches!(dtype, DType::Binary(_) | DType::Utf8(_)),
        "FRSE arrays must be Binary or Utf8, found {dtype}"
    );
    vortex_ensure!(
        data.slice_start <= data.slice_stop && data.slice_stop <= data.unsliced_n_rows,
        "Invalid FRSE slice bounds {}..{} for unsliced_n_rows {}",
        data.slice_start,
        data.slice_stop,
        data.unsliced_n_rows
    );
    vortex_ensure_eq!(
        (data.slice_stop - data.slice_start) as usize,
        len,
        "FRSE slice length does not match array len"
    );
    Ok(())
}

impl VTable for Frse {
    type TypedArrayData = FrseData;
    type OperationsVTable = Self;
    type ValidityVTable = Self;

    fn id(&self) -> ArrayId {
        static ID: CachedId = CachedId::new("vortex.frse");
        *ID
    }

    fn validate(
        &self,
        data: &Self::TypedArrayData,
        dtype: &DType,
        len: usize,
        _slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        validate_parts(dtype, data, len)
    }

    fn nbuffers(_array: ArrayView<'_, Self>) -> usize {
        1
    }

    fn buffer(array: ArrayView<'_, Self>, idx: usize) -> BufferHandle {
        match idx {
            0 => array.wire_bytes_handle().clone(),
            _ => vortex_panic!("FrseArray buffer index {idx} out of bounds"),
        }
    }

    fn buffer_name(_array: ArrayView<'_, Self>, idx: usize) -> Option<String> {
        match idx {
            0 => Some("wire_bytes".to_string()),
            _ => vortex_panic!("FrseArray buffer_name index {idx} out of bounds"),
        }
    }

    fn with_buffers(
        &self,
        array: ArrayView<'_, Self>,
        buffers: &[BufferHandle],
    ) -> VortexResult<ArrayParts<Self>> {
        vortex_ensure_eq!(buffers.len(), 1);
        let data = FrseData::try_new(buffers[0].clone(), array.slice_start(), array.slice_stop())?;
        Ok(ArrayParts::new(
            self.clone(),
            array.dtype().clone(),
            array.len(),
            data,
            array.slots().iter().cloned().collect(),
        ))
    }

    fn slot_name(_array: ArrayView<'_, Self>, idx: usize) -> String {
        FrseSlots::NAMES[idx].to_string()
    }

    fn execute(array: Array<Self>, ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        require_validity!(array, FrseSlots::VALIDITY_CHILD);
        canonicalize_frse(array.as_view(), ctx).map(ExecutionResult::done)
    }

    fn append_to_builder(
        array: ArrayView<'_, Self>,
        builder: &mut dyn ArrayBuilder,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()> {
        if let Some(result) =
            match_each_varbin_builder!(builder, |builder| append_to_varbin(array, builder, ctx))
        {
            return result;
        }

        let Some(builder) = builder.as_any_mut().downcast_mut::<VarBinViewBuilder>() else {
            vortex_bail!("append_to_builder for Frse requires a variable-binary builder")
        };

        if array.is_empty() {
            return Ok(());
        }

        let validity = array
            .array()
            .validity()?
            .execute_mask(array.array().len(), ctx)?;
        let data = array.data();
        let page = data.page();
        let range = data.slice_u32_range();

        if let Some(wd) = page.whole_dictionary() {
            let dict = if let (Some(flat_range), Some(dict_data)) =
                (wd.flat_bytes_range(), wd.dictionary_data())
            {
                (flat_range.len() <= MAX_BUFFER_LEN).then(|| {
                    let dict_count = wd.dictionary_count();
                    let mut start = wd.dictionary_offset(0).unwrap_or(0);
                    let (dict_views, has_outlined) = build_dict_views(
                        dict_data,
                        dict_count as usize,
                        (0..dict_count).map(|id| {
                            let end = wd.dictionary_offset(id + 1).unwrap_or(start);
                            let span = (start, end);
                            start = end;
                            span
                        }),
                    );
                    let buffer = has_outlined.then(|| data.wire_bytes().slice(flat_range));
                    (u128_vec_to_views(dict_views), buffer)
                })
            } else {
                let mut dict_data = Vec::new();
                let mut dict_offsets = Vec::new();
                wd.materialize_dict(&mut dict_data, &mut dict_offsets);
                (dict_data.len() <= MAX_BUFFER_LEN).then(|| {
                    let (dict_views, has_outlined) = build_dict_views(
                        &dict_data,
                        wd.dictionary_count() as usize,
                        dict_offsets.windows(2).map(|w| (w[0], w[1])),
                    );
                    let buffer = has_outlined.then(|| ByteBuffer::from(dict_data));
                    (u128_vec_to_views(dict_views), buffer)
                })
            };

            if let Some((dict_views, buffer)) = dict {
                let mut ids = vec![0u32; array.len()];
                wd.unpack_ids_range(range, &mut ids)
                    .map_err(|e| vortex_err!("FRSE whole-dict id unpack failed: {e}"))?;
                builder.append_views_gathered(buffer, dict_views.as_slice(), &validity, |row| {
                    ids[row] as usize
                });
                return Ok(());
            }
        }

        if (page.total_raw_bytes() as usize) <= MAX_BUFFER_LEN {
            return builder.append_views_built_at(&validity, |start_index| {
                let mut out_bytes = Vec::new();
                let mut views = Vec::new();
                let has_outlined = page
                    .decode()
                    .range_views(range, start_index, &mut out_bytes, &mut views)
                    .map_err(|e| vortex_err!("FRSE view decode failed: {e}"))?;
                let buffers = if has_outlined {
                    vec![ByteBuffer::from(out_bytes)]
                } else {
                    Vec::new()
                };
                Ok((buffers, u128_vec_to_views(views)))
            });
        }

        let (data, offsets) = decode_frse_slice(array)?;
        builder.append_buffer_with_offsets(ByteBuffer::from(data), &offsets, &validity);
        Ok(())
    }
}

fn append_to_varbin<O: OffsetBuilderPType>(
    array: ArrayView<'_, Frse>,
    builder: &mut VarBinBuilder<O>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    let validity = array
        .array()
        .validity()?
        .execute_mask(array.array().len(), ctx)?;
    let (data, offsets) = decode_frse_slice(array)?;
    for (idx, window) in offsets.windows(2).enumerate() {
        if validity.value(idx) {
            builder.append_value(&data[window[0] as usize..window[1] as usize]);
        } else {
            builder.append_null();
        }
    }
    Ok(())
}

impl ValidityVTable<Frse> for Frse {
    fn validity(array: ArrayView<'_, Frse>) -> VortexResult<Validity> {
        Ok(child_to_validity(
            array.validity_child(),
            array.dtype().nullability(),
        ))
    }
}

/// Convenience methods on top of the macro-generated [`FrseArraySlotsExt`].
pub trait FrseArrayExt: TypedArrayRef<Frse> {
    /// The array's [`Validity`], derived from the optional validity child and
    /// the outer dtype's nullability.
    fn array_validity(&self) -> Validity {
        child_to_validity(self.validity_child(), self.dtype().nullability())
    }
}

impl<T: TypedArrayRef<Frse>> FrseArrayExt for T {}
