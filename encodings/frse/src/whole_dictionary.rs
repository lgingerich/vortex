// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Helpers for exposing FRSE `WholeDictionary` blocks as Vortex [`DictArray`]s and
//! zero-expansion [`VarBinViewArray`]s.

use std::ops::ControlFlow;
use std::ops::Range;
use std::sync::Arc;

use frse::WholeDictView;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::IntoArray;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::varbinview::build_views::BinaryView;
use vortex_array::arrays::varbinview::build_views::MAX_BUFFER_LEN;
use vortex_array::arrays::varbinview::build_views::build_views_from_offsets;
use vortex_array::builders::ArrayBuilder;
use vortex_array::builders::VarBinBuilder;
use vortex_array::builders::VarBinViewBuilder;
use vortex_array::dtype::DType;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::OffsetBuilderPType;
use vortex_array::validity::Validity;
use vortex_buffer::Alignment;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_mask::Mask;
use vortex_mask::MaskValues;

use crate::Frse;
use crate::FrseData;

/// Stack chunk size for streaming `WholeDictView::unpack_ids_range` without heap
/// temporaries. Fits in L1 cache (4 KiB) and aligns with FRSE mini-block sizes.
const UNPACK_CHUNK_LEN: usize = 1024;

/// Narrow unsigned integer code width (`u8`, `u16`, or `u32`) for `WholeDictionary` IDs.
trait DictCode: NativePType {
    fn unpack_range(
        wd: WholeDictView<'_>,
        range: Range<u32>,
        out: &mut [Self],
    ) -> Result<(), frse::FrseError>;

    fn from_dict_id(id: u32, dict_count: u32) -> Self;

    fn to_index(self) -> usize;
}

impl DictCode for u8 {
    fn unpack_range(
        wd: WholeDictView<'_>,
        range: Range<u32>,
        out: &mut [Self],
    ) -> Result<(), frse::FrseError> {
        wd.unpack_ids_u8_range(range, out)
    }

    fn from_dict_id(id: u32, dict_count: u32) -> Self {
        debug_assert!(id < dict_count);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "dict_count <= 256 guarantees id fits in u8"
        )]
        {
            id as u8
        }
    }

    fn to_index(self) -> usize {
        usize::from(self)
    }
}

impl DictCode for u16 {
    fn unpack_range(
        wd: WholeDictView<'_>,
        range: Range<u32>,
        out: &mut [Self],
    ) -> Result<(), frse::FrseError> {
        wd.unpack_ids_u16_range(range, out)
    }

    fn from_dict_id(id: u32, dict_count: u32) -> Self {
        debug_assert!(id < dict_count);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "dict_count <= 65536 guarantees id fits in u16"
        )]
        {
            id as u16
        }
    }

    fn to_index(self) -> usize {
        usize::from(self)
    }
}

impl DictCode for u32 {
    fn unpack_range(
        wd: WholeDictView<'_>,
        range: Range<u32>,
        out: &mut [Self],
    ) -> Result<(), frse::FrseError> {
        wd.unpack_ids_range(range, out)
    }

    fn from_dict_id(id: u32, _dict_count: u32) -> Self {
        id
    }

    fn to_index(self) -> usize {
        self as usize
    }
}

macro_rules! dispatch_dict_code {
    ($dict_count:expr, $T:ident => $body:expr) => {{
        let dict_count = $dict_count;
        if dict_count <= u32::from(u8::MAX) + 1 {
            type $T = u8;
            $body
        } else if dict_count <= u32::from(u16::MAX) + 1 {
            type $T = u16;
            $body
        } else {
            type $T = u32;
            $body
        }
    }};
}

/// Memoized dictionary byte buffers and precomputed [`BinaryView`]s for a `WholeDictionary` block.
pub(crate) struct CachedDictViews {
    pub(crate) buffers: Arc<[ByteBuffer]>,
    pub(crate) views: Buffer<BinaryView>,
}

impl CachedDictViews {
    pub(crate) fn from_whole_dictionary(wire_bytes: &ByteBuffer, wd: WholeDictView<'_>) -> Self {
        let mut offsets = Vec::new();
        let dict_bytes = if let Some(flat_range) = wd.flat_bytes_range()
            && wd.copy_flat_dictionary_offsets(&mut offsets)
        {
            wire_bytes.slice_with_alignment(flat_range, Alignment::of::<u8>())
        } else {
            let mut data = Vec::new();
            wd.materialize_dict(&mut data, &mut offsets);
            ByteBuffer::from(data)
        };
        let (buffers, views) = build_views_from_offsets(0, MAX_BUFFER_LEN, dict_bytes, &offsets);
        Self {
            buffers: Arc::from(buffers),
            views,
        }
    }
}

/// Build the non-nullable [`VarBinViewArray`] of unique dictionary entries from `data`'s
/// memoized dictionary views in `O(1)` after the first access.
pub(crate) fn build_dictionary_values(
    data: &FrseData,
    wd: WholeDictView<'_>,
    dtype: &DType,
) -> VortexResult<ArrayRef> {
    let cached = data.dict_views(wd)?;
    // SAFETY: `cached.views` were built by `build_views_from_offsets` over `cached.buffers`,
    // and every anchor in `WholeDictView` is a valid non-null entry of `dtype`.
    Ok(unsafe {
        VarBinViewArray::new_unchecked(
            cached.views.clone(),
            Arc::clone(&cached.buffers),
            dtype.as_nonnullable(),
            Validity::NonNullable,
        )
        .into_array()
    })
}

fn unpack_slice_codes_typed<T: DictCode>(
    array: ArrayView<'_, Frse>,
    wd: WholeDictView<'_>,
    validity: Validity,
) -> VortexResult<ArrayRef> {
    let len = array.len();
    let mut ids = vec![T::default(); len];
    if len > 0 {
        T::unpack_range(wd, array.data().slice_u32_range()?, &mut ids)
            .map_err(|e| vortex_err!("FRSE WholeDictionary unpack_ids_range failed: {e}"))?;
    }
    Ok(PrimitiveArray::new(Buffer::from(ids), validity).into_array())
}

/// Unpack dictionary IDs for `array`'s logical slice directly into the narrowest unsigned integer
/// [`PrimitiveArray`] (`u8` when `dict_count <= 256`, `u16` when `dict_count <= 65536`, `u32`
/// otherwise) without intermediate `u32` staging buffers.
pub(crate) fn unpack_slice_codes(
    array: ArrayView<'_, Frse>,
    wd: WholeDictView<'_>,
    validity: Validity,
) -> VortexResult<ArrayRef> {
    dispatch_dict_code!(wd.dictionary_count(), T => {
        unpack_slice_codes_typed::<T>(array, wd, validity)
    })
}

fn filter_codes_typed<T: DictCode>(
    array: ArrayView<'_, Frse>,
    wd: WholeDictView<'_>,
    values: &MaskValues,
    validity: Validity,
) -> VortexResult<ArrayRef> {
    let true_count = values.true_count();
    let array_len = array.len();
    let slice_start = array.data().slice_u32_range()?.start;
    let dict_count = wd.dictionary_count();
    let mut codes = BufferMut::<T>::with_capacity(true_count);

    if true_count.saturating_mul(4) >= array_len {
        let slices = values.slices();
        let mut scratch = [T::default(); UNPACK_CHUNK_LEN];
        let mut chunk_rel_start = 0usize;
        let mut slice_idx = 0usize;

        while slice_idx < slices.len() && chunk_rel_start < array_len {
            let next_slice_start = slices[slice_idx].0;
            if next_slice_start >= chunk_rel_start + UNPACK_CHUNK_LEN {
                chunk_rel_start = next_slice_start - (next_slice_start % UNPACK_CHUNK_LEN);
            }
            let chunk_rel_end = (chunk_rel_start + UNPACK_CHUNK_LEN).min(array_len);
            let chunk_len = chunk_rel_end - chunk_rel_start;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "slice_start + chunk_rel_end <= slice_stop <= u32::MAX"
            )]
            let abs_start = slice_start + chunk_rel_start as u32;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "slice_start + chunk_rel_end <= slice_stop <= u32::MAX"
            )]
            let abs_end = slice_start + chunk_rel_end as u32;
            T::unpack_range(wd, abs_start..abs_end, &mut scratch[..chunk_len])
                .map_err(|e| vortex_err!("FRSE WholeDictionary unpack_ids_range failed: {e}"))?;

            while slice_idx < slices.len() {
                let (s, e) = slices[slice_idx];
                if s >= chunk_rel_end {
                    break;
                }
                let lo = s.max(chunk_rel_start) - chunk_rel_start;
                let hi = e.min(chunk_rel_end) - chunk_rel_start;
                codes.extend_from_slice(&scratch[lo..hi]);
                if e <= chunk_rel_end {
                    slice_idx += 1;
                } else {
                    break;
                }
            }
            chunk_rel_start = chunk_rel_end;
        }
    } else {
        for &idx in values.indices() {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "slice_start + idx < slice_stop <= u32::MAX"
            )]
            let row_id = slice_start + idx as u32;
            let id = wd
                .id_at(row_id)
                .map_err(|e| vortex_err!("FRSE WholeDictionary id_at failed: {e}"))?;
            codes.push(T::from_dict_id(id, dict_count));
        }
    }

    Ok(PrimitiveArray::new(codes.freeze(), validity).into_array())
}

/// Filter dictionary IDs for `array`'s logical slice by `values` directly into the narrowest
/// unsigned integer [`PrimitiveArray`] with a single output allocation.
pub(crate) fn filter_whole_dictionary_codes(
    array: ArrayView<'_, Frse>,
    wd: WholeDictView<'_>,
    values: &MaskValues,
    validity: Validity,
) -> VortexResult<ArrayRef> {
    dispatch_dict_code!(wd.dictionary_count(), T => {
        filter_codes_typed::<T>(array, wd, values, validity)
    })
}

fn take_codes_typed<T: DictCode>(
    wd: WholeDictView<'_>,
    row_ids: &[u32],
    valid_positions: Option<&[usize]>,
    out_len: usize,
    validity: Validity,
) -> VortexResult<ArrayRef> {
    let dict_count = wd.dictionary_count();
    let codes = match valid_positions {
        None => {
            let mut buf = BufferMut::<T>::with_capacity(row_ids.len());
            for &row_id in row_ids {
                let id = wd
                    .id_at(row_id)
                    .map_err(|e| vortex_err!("FRSE WholeDictionary id_at failed: {e}"))?;
                buf.push(T::from_dict_id(id, dict_count));
            }
            buf.freeze()
        }
        Some(positions) => {
            let mut buf = BufferMut::<T>::zeroed(out_len);
            let slice = buf.as_mut_slice();
            for (k, &pos) in positions.iter().enumerate() {
                let id = wd
                    .id_at(row_ids[k])
                    .map_err(|e| vortex_err!("FRSE WholeDictionary id_at failed: {e}"))?;
                slice[pos] = T::from_dict_id(id, dict_count);
            }
            buf.freeze()
        }
    };
    Ok(PrimitiveArray::new(codes, validity).into_array())
}

/// Gather dictionary IDs for `row_ids` directly into the narrowest unsigned integer
/// [`PrimitiveArray`] with a single output allocation.
pub(crate) fn take_whole_dictionary_codes(
    wd: WholeDictView<'_>,
    row_ids: &[u32],
    valid_positions: Option<&[usize]>,
    out_len: usize,
    validity: Validity,
) -> VortexResult<ArrayRef> {
    dispatch_dict_code!(wd.dictionary_count(), T => {
        take_codes_typed::<T>(wd, row_ids, valid_positions, out_len, validity)
    })
}

/// Convert a `WholeDictionary` [`Frse`] array slice into a Vortex [`DictArray`].
pub(crate) fn whole_dictionary_to_dict_array(
    array: ArrayView<'_, Frse>,
    wd: WholeDictView<'_>,
) -> VortexResult<DictArray> {
    let values = build_dictionary_values(array.data(), wd, array.dtype())?;
    let validity = array.array().validity()?;
    let codes = unpack_slice_codes(array, wd, validity)?;
    DictArray::try_new(codes, values)
}

fn gather_views_typed<T: DictCode>(
    wd: WholeDictView<'_>,
    range: Range<u32>,
    anchor_views: &[BinaryView],
    views: &mut BufferMut<BinaryView>,
) -> VortexResult<()> {
    let mut scratch = [T::default(); UNPACK_CHUNK_LEN];
    let mut pos = range.start;
    while pos < range.end {
        let remaining = (range.end - pos) as usize;
        let chunk_len = remaining.min(UNPACK_CHUNK_LEN);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "chunk_len <= UNPACK_CHUNK_LEN (1024) fits in u32"
        )]
        let end = pos + chunk_len as u32;
        T::unpack_range(wd, pos..end, &mut scratch[..chunk_len])
            .map_err(|e| vortex_err!("FRSE WholeDictionary unpack_ids_range failed: {e}"))?;
        views.extend(
            scratch[..chunk_len]
                .iter()
                .map(|&id| anchor_views[id.to_index()]),
        );
        pos = end;
    }
    Ok(())
}

/// Canonicalize a `WholeDictionary` [`Frse`] array slice into a zero-expansion [`VarBinViewArray`]
/// sharing the memoized dictionary byte buffer(s).
pub(crate) fn canonicalize_whole_dictionary(
    array: ArrayView<'_, Frse>,
    wd: WholeDictView<'_>,
    validity: Validity,
) -> VortexResult<ArrayRef> {
    let cached = array.data().dict_views(wd)?;
    let anchor_views = cached.views.as_slice();
    let len = array.len();
    let mut views = BufferMut::<BinaryView>::with_capacity(len);
    if len > 0 {
        let range = array.data().slice_u32_range()?;
        dispatch_dict_code!(wd.dictionary_count(), T => {
            gather_views_typed::<T>(wd, range, anchor_views, &mut views)?;
        });
    }
    // SAFETY: Every gathered view came from `build_views_from_offsets` over `cached.buffers`, and
    // `views.len() == array.len()` matches `validity`.
    Ok(unsafe {
        VarBinViewArray::new_unchecked(
            views.freeze(),
            Arc::clone(&cached.buffers),
            array.dtype().clone(),
            validity,
        )
        .into_array()
    })
}

fn append_views_typed<T: DictCode>(
    wd: WholeDictView<'_>,
    range: Range<u32>,
    len: usize,
    buffers: Vec<ByteBuffer>,
    views: &[BinaryView],
    validity: &Mask,
    builder: &mut VarBinViewBuilder,
) -> VortexResult<()> {
    let mut ids = vec![T::default(); len];
    T::unpack_range(wd, range, &mut ids)
        .map_err(|e| vortex_err!("FRSE WholeDictionary unpack_ids_range failed: {e}"))?;
    builder.append_views_gathered(buffers, views, validity, |row| ids[row].to_index());
    Ok(())
}

/// Append a `WholeDictionary` [`Frse`] slice directly into a [`VarBinViewBuilder`] by adopting the
/// memoized dictionary buffers once and gathering views without string decompression or byte copies.
pub(crate) fn append_whole_dictionary_to_varbinview(
    array: ArrayView<'_, Frse>,
    wd: WholeDictView<'_>,
    validity: &Mask,
    builder: &mut VarBinViewBuilder,
) -> VortexResult<()> {
    let len = array.len();
    if len == 0 {
        return Ok(());
    }
    let cached = array.data().dict_views(wd)?;
    let buffers = cached.buffers.to_vec();
    let views = cached.views.as_slice();
    let range = array.data().slice_u32_range()?;
    dispatch_dict_code!(wd.dictionary_count(), T => {
        append_views_typed::<T>(wd, range, len, buffers, views, validity, builder)
    })
}

/// Append a `WholeDictionary` [`Frse`] slice directly into a [`VarBinBuilder`] by gathering slices
/// from the dictionary table in mini-block-aligned chunks, avoiding full `decode_frse_slice`
/// scratch allocation.
pub(crate) fn append_whole_dictionary_to_varbin<O: OffsetBuilderPType>(
    array: ArrayView<'_, Frse>,
    wd: WholeDictView<'_>,
    validity: &Mask,
    builder: &mut VarBinBuilder<O>,
) -> VortexResult<()> {
    if array.is_empty() {
        return Ok(());
    }
    let range = array.data().slice_u32_range()?;
    let mut row_idx = 0usize;
    if wd.flat_bytes_range().is_some() {
        let flow = wd
            .try_for_each_id_chunk(range, |ids| {
                for &id in ids {
                    if validity.value(row_idx) {
                        let entry = match wd.flat_dictionary_entry(id) {
                            Ok(Some(entry)) => entry,
                            Ok(None) => {
                                return ControlFlow::Break(vortex_err!(
                                    "FRSE WholeDictionary missing flat dictionary entry for id {id}"
                                ));
                            }
                            Err(e) => {
                                return ControlFlow::Break(vortex_err!(
                                    "FRSE WholeDictionary flat_dictionary_entry failed: {e}"
                                ));
                            }
                        };
                        builder.append_value(entry);
                    } else {
                        builder.append_null();
                    }
                    row_idx += 1;
                }
                ControlFlow::Continue(())
            })
            .map_err(|e| vortex_err!("FRSE WholeDictionary try_for_each_id_chunk failed: {e}"))?;
        if let ControlFlow::Break(err) = flow {
            return Err(err);
        }
        return Ok(());
    }

    let mut dict_data = Vec::new();
    let mut dict_offsets = Vec::new();
    wd.materialize_dict(&mut dict_data, &mut dict_offsets);
    let ControlFlow::Continue(()) = wd
        .try_for_each_id_chunk(range, |ids| {
            for &id in ids {
                if validity.value(row_idx) {
                    let s = dict_offsets[id as usize] as usize;
                    let e = dict_offsets[id as usize + 1] as usize;
                    builder.append_value(&dict_data[s..e]);
                } else {
                    builder.append_null();
                }
                row_idx += 1;
            }
            ControlFlow::<std::convert::Infallible>::Continue(())
        })
        .map_err(|e| vortex_err!("FRSE WholeDictionary try_for_each_id_chunk failed: {e}"))?;
    Ok(())
}
