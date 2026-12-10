// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Debug;
use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hash;
use std::hash::Hasher;
use std::ops::Range;
use std::sync::Arc;
use std::sync::OnceLock;

use frse::DecodeOptions;
use frse::FrseBlock;
use frse::FrseBlockRef;
use frse::WholeDictionaryExport;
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

use crate::canonical::canonicalize_frse;
use crate::canonical::decode_frse_slice;
use crate::whole_dictionary::CachedDictViews;
use crate::whole_dictionary::append_whole_dictionary_to_varbin;
use crate::whole_dictionary::append_whole_dictionary_to_varbinview;

mod plugin;

/// An [`Frse`]-encoded Vortex array.
pub type FrseArray = Array<Frse>;

/// Wire-format metadata persisted alongside the serialized FRSE block buffer.
#[derive(Clone, prost::Message)]
pub struct FrseMetadata {
    /// Number of rows in the underlying unsliced FRSE block.
    #[prost(uint64, tag = "1")]
    pub(crate) unsliced_n_rows: u64,
    /// Inclusive logical slice start into the underlying FRSE block.
    #[prost(uint64, tag = "2")]
    pub(crate) slice_start: u64,
    /// Exclusive logical slice stop into the underlying FRSE block.
    #[prost(uint64, tag = "3")]
    pub(crate) slice_stop: u64,
}

#[array_slots(Frse)]
pub struct FrseSlots {
    /// Optional validity child for the logical array rows (`slice_start..slice_stop`).
    #[slot(0)]
    pub validity_child: Option<ArrayRef>,
}

/// Non-child data for an [`Frse`]-encoded array.
///
/// Buffer 0 holds the self-describing FRSE wire block. Parsing into a [`FrseBlock`]
/// is deferred until the first decode or query and memoized across slices and casts.
#[derive(Clone)]
pub struct FrseData {
    /// The serialized FRSE wire block (buffer 0).
    wire_bytes: BufferHandle,
    /// Total rows in the underlying FRSE block.
    unsliced_n_rows: usize,
    /// Logical slice start (inclusive).
    slice_start: usize,
    /// Logical slice stop (exclusive).
    slice_stop: usize,
    /// Lazily deserialized and validated [`FrseBlock`].
    block: Arc<OnceLock<Arc<FrseBlock>>>,
    /// Lazily built dictionary buffers and [`BinaryView`](vortex_array::arrays::varbinview::build_views::BinaryView)s
    /// for `WholeDictionary` blocks, shared across slices and casts.
    dict_views: Arc<OnceLock<CachedDictViews>>,
}

impl FrseData {
    /// Create [`FrseData`] from a serialized wire buffer and slice bounds.
    pub fn try_new(
        wire_bytes: BufferHandle,
        unsliced_n_rows: usize,
        slice_start: usize,
        slice_stop: usize,
    ) -> VortexResult<Self> {
        vortex_ensure!(
            slice_start <= slice_stop && slice_stop <= unsliced_n_rows,
            "Invalid FRSE slice bounds {slice_start}..{slice_stop} for block with {unsliced_n_rows} rows"
        );
        Ok(Self {
            wire_bytes,
            unsliced_n_rows,
            slice_start,
            slice_stop,
            block: Arc::new(OnceLock::new()),
            dict_views: Arc::new(OnceLock::new()),
        })
    }

    /// Create unsliced [`FrseData`] with an already-materialized [`FrseBlock`], avoiding a
    /// redundant wire parse on first use.
    pub fn from_block(wire_bytes: BufferHandle, block: FrseBlock) -> Self {
        let unsliced_n_rows = block.row_count() as usize;
        Self {
            wire_bytes,
            unsliced_n_rows,
            slice_start: 0,
            slice_stop: unsliced_n_rows,
            block: Arc::new(OnceLock::from(Arc::new(block))),
            dict_views: Arc::new(OnceLock::new()),
        }
    }

    /// Return a logically sliced view sharing the wire buffer and memoized block cache.
    pub fn with_slice(&self, range: Range<usize>) -> VortexResult<Self> {
        let len = self.slice_stop - self.slice_start;
        vortex_ensure!(
            range.start <= range.end && range.end <= len,
            "FRSE slice {}..{} out of bounds for len {len}",
            range.start,
            range.end
        );
        Ok(Self {
            wire_bytes: self.wire_bytes.clone(),
            unsliced_n_rows: self.unsliced_n_rows,
            slice_start: self.slice_start + range.start,
            slice_stop: self.slice_start + range.end,
            block: Arc::clone(&self.block),
            dict_views: Arc::clone(&self.dict_views),
        })
    }

    /// The serialized FRSE wire bytes as a host [`ByteBuffer`].
    pub fn wire_bytes(&self) -> &ByteBuffer {
        self.wire_bytes.as_host()
    }

    /// The [`BufferHandle`] holding the FRSE wire bytes (buffer 0).
    pub fn wire_bytes_handle(&self) -> &BufferHandle {
        &self.wire_bytes
    }

    /// Total rows in the underlying unsliced FRSE block.
    pub fn unsliced_n_rows(&self) -> usize {
        self.unsliced_n_rows
    }

    /// Logical slice start (inclusive).
    pub fn slice_start(&self) -> usize {
        self.slice_start
    }

    /// Logical slice stop (exclusive).
    pub fn slice_stop(&self) -> usize {
        self.slice_stop
    }

    /// Logical row range in the underlying FRSE block.
    pub fn slice_range(&self) -> Range<usize> {
        self.slice_start..self.slice_stop
    }

    /// Logical row range in the underlying FRSE block as `Range<u32>`.
    pub(crate) fn slice_u32_range(&self) -> VortexResult<Range<u32>> {
        let start = u32::try_from(self.slice_start)
            .map_err(|_| vortex_err!("FRSE slice_start overflows u32"))?;
        let stop = u32::try_from(self.slice_stop)
            .map_err(|_| vortex_err!("FRSE slice_stop overflows u32"))?;
        Ok(start..stop)
    }

    /// Whether this array covers the full underlying FRSE block.
    pub fn is_unsliced(&self) -> bool {
        self.slice_start == 0 && self.slice_stop == self.unsliced_n_rows
    }

    /// Return the already-memoized [`FrseBlock`] without triggering a parse.
    pub(crate) fn block_if_loaded(&self) -> Option<&Arc<FrseBlock>> {
        self.block.get()
    }

    /// Borrow the memoized dictionary buffers and views for a `WholeDictionary` block,
    /// building them once on first access.
    pub(crate) fn dict_views(
        &self,
        wd: WholeDictionaryExport<'_>,
    ) -> VortexResult<&CachedDictViews> {
        vortex_ensure!(
            wd.dictionary_count() > 0,
            "WholeDictionaryExport must have at least one entry"
        );
        Ok(self
            .dict_views
            .get_or_init(|| CachedDictViews::from_whole_dictionary(wd)))
    }

    /// Borrow the memoized [`FrseBlock`], materializing from `block_ref` (skipping redundant
    /// CRC32C verification) if not yet cached.
    pub(crate) fn block_from_ref(
        &self,
        block_ref: &FrseBlockRef<'_>,
    ) -> VortexResult<&Arc<FrseBlock>> {
        if let Some(block) = self.block.get() {
            return Ok(block);
        }
        let parsed = block_ref
            .to_owned_block()
            .map_err(|e| vortex_err!("Invalid FRSE block: {e}"))?;
        vortex_ensure_eq!(
            parsed.row_count() as usize,
            self.unsliced_n_rows,
            "FRSE wire block row count ({}) does not match metadata ({})",
            parsed.row_count(),
            self.unsliced_n_rows
        );
        Ok(self.block.get_or_init(|| Arc::new(parsed)))
    }

    /// Borrow the memoized [`FrseBlock`], parsing `wire_bytes` on first access.
    pub fn block(&self) -> VortexResult<&Arc<FrseBlock>> {
        if let Some(block) = self.block.get() {
            return Ok(block);
        }
        let parsed =
            FrseBlock::from_bytes_trusted(self.wire_bytes().as_slice(), &DecodeOptions::default())
                .map_err(|e| vortex_err!("Invalid FRSE block: {e}"))?;
        vortex_ensure_eq!(
            parsed.row_count() as usize,
            self.unsliced_n_rows,
            "FRSE wire block row count ({}) does not match metadata ({})",
            parsed.row_count(),
            self.unsliced_n_rows
        );
        Ok(self.block.get_or_init(|| Arc::new(parsed)))
    }

    /// Borrow `block`'s [`WholeDictionaryExport`] when `block` is a non-empty `WholeDictionary`
    /// block and `row_count > dict_len` (or `reuse_if_cached && self.dict_views.get().is_some()`).
    ///
    /// Checks `block.whole_dictionary_count()` before calling `block.as_whole_dictionary()` so
    /// deferred `LazyAnchorTable` decompression is skipped whenever the row-count guard rejects
    /// dictionary sharing.
    pub(crate) fn whole_dictionary_for_len<'a>(
        &self,
        block: &'a FrseBlock,
        row_count: usize,
        reuse_if_cached: bool,
    ) -> Option<WholeDictionaryExport<'a>> {
        let dict_len = block.whole_dictionary_count()?;
        if dict_len == 0
            || (row_count <= dict_len && !(reuse_if_cached && self.dict_views.get().is_some()))
        {
            return None;
        }
        block.as_whole_dictionary()
    }

    /// Borrow a lightweight zero-copy [`FrseBlockRef`] over `wire_bytes`.
    pub fn block_ref(&self) -> VortexResult<FrseBlockRef<'_>> {
        let block_ref = FrseBlockRef::from_bytes_trusted(
            self.wire_bytes().as_slice(),
            &DecodeOptions::default(),
        )
        .map_err(|e| vortex_err!("Invalid FRSE block header: {e}"))?;
        vortex_ensure_eq!(
            block_ref.row_count() as usize,
            self.unsliced_n_rows,
            "FRSE wire block row count ({}) does not match metadata ({})",
            block_ref.row_count(),
            self.unsliced_n_rows
        );
        Ok(block_ref)
    }

    /// Borrow a prune-first view over this block: uses the memoized [`FrseBlock`] if already
    /// loaded, otherwise borrows a zero-copy [`FrseBlockRef`] without parsing block tables.
    pub(crate) fn pruner(&self) -> VortexResult<FrsePruner<'_>> {
        match self.block_if_loaded() {
            Some(block) => Ok(FrsePruner::Loaded(block)),
            None => Ok(FrsePruner::Borrowed {
                data: self,
                block_ref: self.block_ref()?,
            }),
        }
    }

    /// Prune using the zero-copy [`FrseBlockRef`] when unloaded, then materialize the
    /// [`FrseBlock`] and re-check with its block-level pruning methods if not pruned.
    ///
    /// Returns `Ok(None)` when either pruning stage proves no non-null row can match.
    pub(crate) fn block_unless_pruned(
        &self,
        check_ref: impl FnOnce(&FrseBlockRef<'_>) -> bool,
        check_block: impl FnOnce(&FrseBlock) -> bool,
    ) -> VortexResult<Option<&Arc<FrseBlock>>> {
        let block = match self.block_if_loaded() {
            Some(block) => block,
            None => {
                let block_ref = self.block_ref()?;
                if !check_ref(&block_ref) {
                    return Ok(None);
                }
                self.block_from_ref(&block_ref)?
            }
        };
        if !check_block(block) {
            return Ok(None);
        }
        Ok(Some(block))
    }
}

/// Prune-first view over an [`FrseData`] block that avoids materializing [`FrseBlock`] when
/// zero-copy [`FrseBlockRef`] metadata can answer the query.
#[allow(clippy::large_enum_variant)]
pub(crate) enum FrsePruner<'a> {
    Loaded(&'a Arc<FrseBlock>),
    Borrowed {
        data: &'a FrseData,
        block_ref: FrseBlockRef<'a>,
    },
}

impl<'a> FrsePruner<'a> {
    /// Number of valid (non-null) rows in the underlying unsliced FRSE block.
    pub(crate) fn valid_count(&self) -> u32 {
        match self {
            Self::Loaded(block) => block.valid_count(),
            Self::Borrowed { block_ref, .. } => block_ref.valid_count(),
        }
    }

    /// Number of null rows in the underlying unsliced FRSE block.
    pub(crate) fn null_count(&self) -> u32 {
        match self {
            Self::Loaded(block) => block.null_count(),
            Self::Borrowed { block_ref, .. } => block_ref.null_count(),
        }
    }

    /// Borrow `(min, max)` non-null values if available without materializing a full block.
    pub(crate) fn value_min_max(&self) -> Option<(&[u8], &[u8])> {
        match self {
            Self::Loaded(block) => block.value_min().zip(block.value_max()),
            Self::Borrowed { block_ref, .. } => block_ref.value_min().zip(block_ref.value_max()),
        }
    }

    /// Materialize and borrow the full [`FrseBlock`], reusing the already-validated header.
    pub(crate) fn into_block(self) -> VortexResult<&'a Arc<FrseBlock>> {
        match self {
            Self::Loaded(block) => Ok(block),
            Self::Borrowed { data, block_ref } => data.block_from_ref(&block_ref),
        }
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
        let len = data.slice_stop - data.slice_start;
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
        data.slice_stop - data.slice_start,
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

    fn supports_selection_mask(&self) -> bool {
        true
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
        let mut data = array.data().clone();
        data.wire_bytes = buffers[0].clone();
        // Drop cached block and dictionary views since the replacement buffer may differ.
        data.block = Arc::new(OnceLock::new());
        data.dict_views = Arc::new(OnceLock::new());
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

        let validity = array
            .array()
            .validity()?
            .execute_mask(array.array().len(), ctx)?;
        let block = array.data().block()?;
        // Only adopt the shared dictionary buffer on `WholeDictionary` when the slice is larger
        // than the dictionary (or views are already cached), so tiny slices don't pin large
        // unreferenced dictionary buffers.
        if let Some(wd) = array
            .data()
            .whole_dictionary_for_len(block, array.len(), true)
        {
            return append_whole_dictionary_to_varbinview(array, wd, &validity, builder);
        }
        let (data, offsets) = decode_frse_slice(array)?;
        let lengths: Vec<u32> = offsets.windows(2).map(|w| w[1] - w[0]).collect();
        builder.append_buffer_with_lengths(ByteBuffer::from(data), &lengths, &validity);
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
    let block = array.data().block()?;
    if let Some(wd) = block.as_whole_dictionary() {
        return append_whole_dictionary_to_varbin(array, wd, &validity, builder);
    }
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
