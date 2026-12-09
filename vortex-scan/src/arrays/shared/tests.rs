// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::LazyLock;

use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::assert_arrays_eq;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::validity::Validity;
use vortex_buffer::buffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_session::VortexSession;

use crate::arrays::shared::Shared;
use crate::arrays::shared::SharedArrayExt;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    crate::initialize(&session);
    session
});

#[test]
fn shared_array_caches_on_canonicalize() -> VortexResult<()> {
    let array = PrimitiveArray::new(buffer![1i32, 2, 3], Validity::NonNullable).into_array();
    let shared = Shared::new(array);

    let mut ctx = SESSION.create_execution_ctx();

    let first = shared.get_or_compute(|source| source.clone().execute::<Canonical>(&mut ctx))?;

    // Second call should return cached without invoking the closure.
    let second = shared.get_or_compute(|_| panic!("should not execute twice"))?;

    assert!(ArrayRef::ptr_eq(&first, &second));
    assert_arrays_eq!(first, PrimitiveArray::from_iter([1i32, 2, 3]), &mut ctx);

    Ok(())
}

#[test]
fn shared_selective_take_does_not_initialize_cache() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let values: Vec<Option<String>> = (0..20)
        .map(|i| (i % 7 != 0).then(|| format!("value-{i:02}")))
        .collect();
    let source = VarBinViewArray::from_iter(
        values.iter().map(|v| v.as_deref()),
        DType::Utf8(Nullability::Nullable),
    )
    .into_array();
    let shared = Shared::new(source);

    // 4 * 4 < 20: selective take should bypass Shared's OnceLock cache.
    let indices =
        PrimitiveArray::from_option_iter([Some(15u32), None, Some(7), Some(2)]).into_array();
    let taken = DictArray::try_new(indices, shared.clone().into_array())?
        .into_array()
        .execute::<Canonical>(&mut ctx)?
        .into_array();

    assert!(
        shared.data().cached_result().is_none(),
        "selective take must not initialize Shared cache"
    );

    let expected = VarBinViewArray::from_iter(
        [Some("value-15"), None, None, Some("value-02")],
        DType::Utf8(Nullability::Nullable),
    );
    assert_arrays_eq!(taken, expected, &mut ctx);

    Ok(())
}

#[test]
fn shared_empty_take_does_not_initialize_cache() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let source = VarBinViewArray::from_iter(
        [Some("alpha"), Some("beta"), Some("gamma"), Some("delta")],
        DType::Utf8(Nullability::NonNullable),
    )
    .into_array();
    let shared = Shared::new(source);

    let empty_indices = PrimitiveArray::empty::<u32>(Nullability::Nullable).into_array();
    let taken = DictArray::try_new(empty_indices, shared.clone().into_array())?
        .into_array()
        .execute::<Canonical>(&mut ctx)?
        .into_array();

    assert!(shared.data().cached_result().is_none());
    assert_eq!(taken.len(), 0);
    assert_eq!(taken.dtype(), &DType::Utf8(Nullability::Nullable));

    Ok(())
}

#[test]
fn shared_dense_take_initializes_and_reuses_cache() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let values: Vec<String> = (0..20).map(|i| format!("row-{i:02}")).collect();
    let source = VarBinViewArray::from_iter_str(values.iter().map(String::as_str)).into_array();
    let shared = Shared::new(source);

    // 5 * 4 >= 20: dense take should populate Shared's cache.
    let dense_indices = buffer![0u32, 4, 8, 12, 16].into_array();
    let dense_taken = DictArray::try_new(dense_indices, shared.clone().into_array())?
        .into_array()
        .execute::<Canonical>(&mut ctx)?
        .into_array();

    let cached_ptr = shared
        .data()
        .cached_result()
        .ok_or_else(|| vortex_err!("dense take should initialize Shared cache"))?
        .clone()?;

    let expected_dense =
        VarBinViewArray::from_iter_str(["row-00", "row-04", "row-08", "row-12", "row-16"]);
    assert_arrays_eq!(dense_taken, expected_dense, &mut ctx);

    // Subsequent selective take should read from the initialized cache.
    let sparse_indices = buffer![19u32, 1].into_array();
    let sparse_taken = DictArray::try_new(sparse_indices, shared.clone().into_array())?
        .into_array()
        .execute::<Canonical>(&mut ctx)?
        .into_array();

    let cached_after = shared
        .data()
        .cached_result()
        .ok_or_else(|| vortex_err!("cache should remain initialized"))?
        .clone()?;
    assert!(ArrayRef::ptr_eq(&cached_ptr, &cached_after));

    let expected_sparse = VarBinViewArray::from_iter_str(["row-19", "row-01"]);
    assert_arrays_eq!(sparse_taken, expected_sparse, &mut ctx);

    Ok(())
}

#[test]
fn shared_take_propagates_cached_error() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let source = PrimitiveArray::from_iter(0i32..20).into_array();
    let shared = Shared::new(source);

    let err = shared.get_or_compute(|_| Err(vortex_err!("cached failure")));
    assert!(err.is_err());

    let indices = buffer![0u32].into_array();
    let result = DictArray::try_new(indices, shared.into_array())?
        .into_array()
        .execute::<Canonical>(&mut ctx);
    assert!(result.is_err());

    Ok(())
}
