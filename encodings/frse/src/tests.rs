// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::LazyLock;

use vortex_array::ArrayContext;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::Constant;
use vortex_array::arrays::VarBinArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::assert_arrays_eq;
use vortex_array::builders::ArrayBuilder;
use vortex_array::builders::VarBinBuilder;
use vortex_array::builders::VarBinViewBuilder;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::serde::SerializeOptions;
use vortex_array::serde::SerializedArray;
use vortex_buffer::BufferAllocatorRef;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;

use crate::CodecConfig;
use crate::Frse;
use crate::FrseArray;
use crate::frse_compress;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    crate::initialize(&session);
    session
});

fn compress_frse(array: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<FrseArray> {
    frse_compress(array, CodecConfig::default(), ctx)?
        .try_downcast::<Frse>()
        .map_err(|array| vortex_err!("expected Frse array, got {}", array.encoding_id()))
}

fn sample_urls() -> VarBinArray {
    VarBinArray::from_iter(
        [
            Some("https://shop.example.com/checkout/cart"),
            Some("https://shop.example.com/checkout/pay"),
            Some("https://shop.example.com/products/4410"),
            Some("ftp://files.example.com/archive/2026.tar.gz"),
            Some("https://shop.example.com/checkout/cart"),
        ],
        DType::Utf8(Nullability::NonNullable),
    )
}

fn sample_nullable() -> VarBinArray {
    VarBinArray::from_iter(
        [
            Some("US"),
            None,
            Some(""),
            Some("DE"),
            None,
            Some("US"),
            Some("CA"),
        ],
        DType::Utf8(Nullability::Nullable),
    )
}

fn roundtrip_serde(array: &ArrayRef) -> VortexResult<ArrayRef> {
    let ctx = ArrayContext::empty();
    let buffers = array.serialize(&ctx, &SESSION, &SerializeOptions::default())?;
    let mut flat = ByteBufferMut::empty();
    for buf in buffers {
        flat.extend_from_slice(buf.as_slice());
    }
    let bytes = flat.freeze();
    let serialized = SerializedArray::try_from(bytes)?;
    serialized.decode(
        array.dtype(),
        array.len(),
        &ReadContext::new(ctx.to_ids()),
        &SESSION,
    )
}

#[test]
fn test_roundtrip_utf8_and_binary() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let input = sample_urls().into_array();
    let encoded = compress_frse(&input, &mut ctx)?;
    assert_arrays_eq!(encoded.into_array(), input, &mut ctx);

    let bin = VarBinArray::from_iter(
        [Some(b"\x00\x01\xff".as_slice()), None, Some(b"hello")],
        DType::Binary(Nullability::Nullable),
    )
    .into_array();
    let encoded_bin = compress_frse(&bin, &mut ctx)?;
    assert_arrays_eq!(encoded_bin.into_array(), bin, &mut ctx);
    Ok(())
}

#[test]
fn test_nullable_and_empty_and_all_null() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();

    let nullable = sample_nullable().into_array();
    let encoded = compress_frse(&nullable, &mut ctx)?;
    assert_arrays_eq!(encoded.into_array(), nullable, &mut ctx);

    let empty = VarBinViewArray::from_iter_str(std::iter::empty::<&str>()).into_array();
    let encoded_empty = compress_frse(&empty, &mut ctx)?;
    assert_eq!(encoded_empty.len(), 0);
    assert_arrays_eq!(encoded_empty.into_array(), empty, &mut ctx);

    let all_null = VarBinArray::from_iter(
        [None::<&str>, None, None],
        DType::Utf8(Nullability::Nullable),
    )
    .into_array();
    let encoded_null = frse_compress(&all_null, CodecConfig::default(), &mut ctx)?;
    assert!(encoded_null.is::<Constant>());
    assert_arrays_eq!(encoded_null, all_null, &mut ctx);
    Ok(())
}

#[test]
fn test_scalar_at() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let input = sample_nullable().into_array();
    let encoded = compress_frse(&input, &mut ctx)?.into_array();
    for i in 0..input.len() {
        let actual = encoded.execute_scalar(i, &mut ctx)?;
        let expected = input.execute_scalar(i, &mut ctx)?;
        assert_eq!(actual, expected, "mismatch at row {i}");
    }
    Ok(())
}

#[test]
fn test_serde_roundtrip() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let input = sample_nullable().into_array();
    let encoded = compress_frse(&input, &mut ctx)?.into_array();
    let decoded = roundtrip_serde(&encoded)?;
    assert!(decoded.is::<Frse>());
    assert_arrays_eq!(decoded, input, &mut ctx);
    Ok(())
}

#[test]
fn test_append_to_builders() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let input = sample_nullable().into_array();
    let encoded = compress_frse(&input, &mut ctx)?.into_array();

    let mut vb_builder = VarBinBuilder::<i32>::with_capacity_in(
        input.dtype().clone(),
        input.len(),
        BufferAllocatorRef::static_ref(),
    );
    encoded.append_to_builder(&mut vb_builder, &mut ctx)?;
    assert_arrays_eq!(vb_builder.finish(), input, &mut ctx);

    let mut vbv_builder = VarBinViewBuilder::with_capacity_in(
        input.dtype().clone(),
        input.len(),
        BufferAllocatorRef::static_ref().clone(),
    );
    encoded.append_to_builder(&mut vbv_builder, &mut ctx)?;
    assert_arrays_eq!(vbv_builder.finish(), input, &mut ctx);
    Ok(())
}
