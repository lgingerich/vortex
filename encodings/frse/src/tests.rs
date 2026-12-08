// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::LazyLock;

use rstest::rstest;
use vortex_array::ArrayContext;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::NumericalAggregateOpts;
use vortex_array::aggregate_fn::fns::min_max::min_max;
use vortex_array::aggregate_fn::fns::uncompressed_size_in_bytes::uncompressed_size_in_bytes;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::ScalarFnArray;
use vortex_array::arrays::VarBinArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::assert_arrays_eq;
use vortex_array::builders::ArrayBuilder;
use vortex_array::builders::VarBinBuilder;
use vortex_array::builders::VarBinViewBuilder;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::compute::conformance::cast::test_cast_conformance;
use vortex_array::compute::conformance::consistency::test_array_consistency;
use vortex_array::compute::conformance::filter::test_filter_conformance;
use vortex_array::compute::conformance::take::test_take_conformance;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::scalar_fn::EmptyOptions;
use vortex_array::scalar_fn::ScalarFnVTableExt;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::serde::SerializeOptions;
use vortex_array::serde::SerializedArray;
use vortex_buffer::BufferAllocatorRef;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_functions::between::BetweenOptions;
use vortex_functions::between::StrictComparison;
use vortex_functions::builtins::ArrayFunctions;
use vortex_functions::byte_length::ByteLength;
use vortex_functions::like::Like;
use vortex_functions::like::LikeOptions;
use vortex_mask::Mask;
use vortex_session::VortexSession;
use vortex_session::registry::ReadContext;

use crate::CodecConfig;
use crate::Frse;
use crate::FrseArray;
use crate::frse_compress;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty();
    vortex_functions::initialize(&session);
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
            Some("https://shop.example.com/CHECKOUT/pay"),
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
fn test_serde_roundtrip_unsliced_and_sliced() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let input = sample_nullable().into_array();
    let encoded = compress_frse(&input, &mut ctx)?.into_array();
    let decoded = roundtrip_serde(&encoded)?;
    assert!(decoded.is::<Frse>());
    assert_arrays_eq!(decoded, input, &mut ctx);

    let sliced_input = input.slice(1..6)?;
    let sliced_encoded = encoded.slice(1..6)?.optimize_ctx(&ctx)?;
    assert!(sliced_encoded.is::<Frse>());
    let sliced_decoded = roundtrip_serde(&sliced_encoded)?;
    assert!(sliced_decoded.is::<Frse>());
    assert_arrays_eq!(sliced_decoded, sliced_input, &mut ctx);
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

#[rstest]
#[case(CompareOperator::Eq)]
#[case(CompareOperator::NotEq)]
#[case(CompareOperator::Lt)]
#[case(CompareOperator::Lte)]
#[case(CompareOperator::Gt)]
#[case(CompareOperator::Gte)]
fn test_compare_pushdown_unsliced_and_sliced(#[case] op: CompareOperator) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let input = sample_nullable().into_array();
    let encoded = compress_frse(&input, &mut ctx)?.into_array();

    for needle in [
        "",
        "DE",
        "US",
        "ZZZ",
        "https://shop.example.com/CHECKOUT/pay",
    ] {
        let rhs = ConstantArray::new(needle, input.len()).into_array();
        let actual = encoded.compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?;
        let expected = input.compare(rhs, op, CompareMode::TOTAL_ORDER)?;
        assert_arrays_eq!(actual, expected, &mut ctx);

        let sliced_in = input.slice(1..7)?;
        let sliced_enc = encoded.slice(1..7)?;
        let rhs_sliced = ConstantArray::new(needle, sliced_in.len()).into_array();
        let actual_s = sliced_enc.compare(rhs_sliced.clone(), op, CompareMode::TOTAL_ORDER)?;
        let expected_s = sliced_in.compare(rhs_sliced, op, CompareMode::TOTAL_ORDER)?;
        assert_arrays_eq!(actual_s, expected_s, &mut ctx);
    }
    Ok(())
}

#[rstest]
#[case(StrictComparison::NonStrict, StrictComparison::NonStrict)]
#[case(StrictComparison::Strict, StrictComparison::NonStrict)]
#[case(StrictComparison::NonStrict, StrictComparison::Strict)]
#[case(StrictComparison::Strict, StrictComparison::Strict)]
fn test_between_pushdown(
    #[case] lower_strict: StrictComparison,
    #[case] upper_strict: StrictComparison,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let input = sample_nullable().into_array();
    let encoded = compress_frse(&input, &mut ctx)?.into_array();
    let opts = BetweenOptions {
        lower_strict,
        upper_strict,
    };

    let lower = ConstantArray::new("CA", input.len()).into_array();
    let upper = ConstantArray::new("US", input.len()).into_array();
    let actual = encoded
        .clone()
        .between(lower.clone(), upper.clone(), opts.clone())?;
    let expected = input.clone().between(lower, upper, opts.clone())?;
    assert_arrays_eq!(actual, expected, &mut ctx);

    // Sliced between
    let sliced_in = input.slice(2..7)?;
    let sliced_enc = encoded.slice(2..7)?;
    let lower_s = ConstantArray::new("CA", sliced_in.len()).into_array();
    let upper_s = ConstantArray::new("US", sliced_in.len()).into_array();
    let actual_s = sliced_enc.between(lower_s.clone(), upper_s.clone(), opts.clone())?;
    let expected_s = sliced_in.between(lower_s, upper_s, opts)?;
    assert_arrays_eq!(actual_s, expected_s, &mut ctx);
    Ok(())
}

#[rstest]
#[case("US", false, false)]
#[case("us", false, true)]
#[case("https://shop.example.com/%", false, false)]
#[case("HTTPS://SHOP.EXAMPLE.COM/%", false, true)]
#[case("%/pay", false, false)]
#[case("%/PAY", false, true)]
#[case("%checkout%", false, false)]
#[case("%CHECKOUT%", false, true)]
#[case("%", false, false)]
#[case("U_", false, false)]
#[case("https://shop.example.com/%", true, false)]
fn test_like_pushdown(
    #[case] pattern: &str,
    #[case] negated: bool,
    #[case] case_insensitive: bool,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let input = sample_nullable().into_array();
    let encoded = compress_frse(&input, &mut ctx)?.into_array();
    let opts = LikeOptions {
        negated,
        case_insensitive,
    };

    let pat = ConstantArray::new(pattern, input.len()).into_array();
    let actual = Like::try_new(encoded.clone(), pat.clone(), opts)?.into_array();
    let expected = Like::try_new(input.clone(), pat, opts)?.into_array();
    assert_arrays_eq!(actual, expected, &mut ctx);

    let sliced_in = input.slice(1..8)?;
    let sliced_enc = encoded.slice(1..8)?;
    let pat_s = ConstantArray::new(pattern, sliced_in.len()).into_array();
    let actual_s = Like::try_new(sliced_enc, pat_s.clone(), opts)?.into_array();
    let expected_s = Like::try_new(sliced_in, pat_s, opts)?.into_array();
    assert_arrays_eq!(actual_s, expected_s, &mut ctx);
    Ok(())
}

#[test]
fn test_byte_length_uncompressed_size_and_min_max() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let input = sample_nullable().into_array();
    let encoded = compress_frse(&input, &mut ctx)?.into_array();

    // ByteLength
    let byte_len = |arr: &ArrayRef| -> VortexResult<ArrayRef> {
        Ok(ScalarFnArray::try_new(ByteLength.bind(EmptyOptions), vec![arr.clone()])?.into_array())
    };
    assert_arrays_eq!(byte_len(&encoded)?, byte_len(&input)?, &mut ctx);
    assert_arrays_eq!(
        byte_len(&encoded.slice(1..7)?)?,
        byte_len(&input.slice(1..7)?)?,
        &mut ctx
    );

    // UncompressedSizeInBytes
    let canonical = input
        .clone()
        .execute::<VarBinViewArray>(&mut ctx)?
        .into_array();
    assert_eq!(
        uncompressed_size_in_bytes(&encoded, &mut ctx)?,
        uncompressed_size_in_bytes(&canonical, &mut ctx)?
    );
    let sliced_canonical = input
        .slice(1..7)?
        .execute::<VarBinViewArray>(&mut ctx)?
        .into_array();
    assert_eq!(
        uncompressed_size_in_bytes(&encoded.slice(1..7)?, &mut ctx)?,
        uncompressed_size_in_bytes(&sliced_canonical, &mut ctx)?
    );

    // MinMax
    let actual_mm = min_max(&encoded, &mut ctx, NumericalAggregateOpts::default())?;
    let expected_mm = min_max(&canonical, &mut ctx, NumericalAggregateOpts::default())?;
    assert_eq!(actual_mm, expected_mm);
    Ok(())
}

#[test]
fn test_conformance_suites() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    for input in [sample_urls().into_array(), sample_nullable().into_array()] {
        let encoded = compress_frse(&input, &mut ctx)?.into_array();
        test_array_consistency(&encoded, &mut ctx);
        test_filter_conformance(&encoded, &mut ctx);
        test_take_conformance(&encoded, &mut ctx);
        test_cast_conformance(&encoded, &mut ctx);
    }
    Ok(())
}

fn sample_whole_dict_nullable(n: usize) -> VarBinArray {
    let vals = [
        Some("https://shop.example.com/google/cart"),
        None,
        Some("https://shop.example.com/checkout/pay"),
        Some("https://docs.example.com/Google/guide"),
        Some("ftp://files.example.com/archive"),
    ];
    VarBinArray::from_iter(
        (0..n).map(|i| vals[i % vals.len()]),
        DType::Utf8(Nullability::Nullable),
    )
}

fn sample_framed_nullable(n: usize) -> VarBinArray {
    let values: Vec<Option<String>> = (0..n)
        .map(|i| {
            if i % 11 == 0 {
                None
            } else if i % 7 == 0 {
                Some(format!(
                    "https://search.example.com/google/item/{i:05}/page?q=abc{i}"
                ))
            } else if i % 5 == 0 {
                Some(format!(
                    "https://shop.example.com/GOOGLE/product/{i:05}/details"
                ))
            } else {
                Some(format!(
                    "https://cdn.example.com/assets/v2/file_{i:05}.bundle.js"
                ))
            }
        })
        .collect();
    VarBinArray::from_iter(
        values.iter().map(|v| v.as_deref()),
        DType::Utf8(Nullability::Nullable),
    )
}

fn eval_mask_with_selection(
    expr_arr: ArrayRef,
    sel_mask: &Mask,
    apply_ctx_mask: bool,
) -> VortexResult<Mask> {
    let mut ctx = SESSION.create_execution_ctx();
    if apply_ctx_mask {
        ctx = ctx.with_selection_mask(sel_mask.clone());
    }
    let out = expr_arr.fill_null(false)?.execute::<Mask>(&mut ctx)?;
    Ok(sel_mask & &out)
}

#[test]
fn test_selection_mask_pushdown_like_compare_between() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let n = 197; // non-word-aligned length (> 3 u64 words)
    let datasets = [
        sample_whole_dict_nullable(n).into_array(),
        sample_framed_nullable(n).into_array(),
    ];

    // Slice ranges covering unsliced, non-word-aligned start, and straddling word boundaries.
    let slices: &[Option<std::ops::Range<usize>>] = &[None, Some(5..140), Some(63..195)];

    for input in datasets {
        let encoded = compress_frse(&input, &mut ctx)?.into_array();
        assert!(encoded.supports_selection_mask());

        for slice in slices {
            let (in_arr, enc_arr) = match slice {
                Some(r) => (input.slice(r.clone())?, encoded.slice(r.clone())?),
                None => (input.clone(), encoded.clone()),
            };
            let len = in_arr.len();

            // Build sparse, dense, sliced-bit-offset, all-false, and all-true masks.
            let sparse = Mask::from_iter((0..len).map(|i| i % 17 == 0));
            let dense = Mask::from_iter((0..len).map(|i| i % 3 != 0));
            let offset_full = Mask::from_iter((0..len + 13).map(|i| i % 5 == 1 || i % 9 == 0));
            let offset_sliced = offset_full.slice(7..7 + len);
            let masks = [
                sparse,
                dense,
                offset_sliced,
                Mask::new_false(len),
                Mask::new_true(len),
            ];

            for mask in &masks {
                // LIKE: equals, starts_with, ends_with, contains (case-sensitive, CI, negated).
                for (pat, negated, ci) in [
                    ("https://shop.example.com/google/cart", false, false),
                    ("https://search.example.com/%", false, false),
                    ("%/details", false, false),
                    ("%google%", false, false),
                    ("%google%", false, true),
                    ("%google%", true, false),
                    ("%nonexistent_xyz%", false, false),
                    ("%", false, false),
                ] {
                    let opts = LikeOptions {
                        negated,
                        case_insensitive: ci,
                    };
                    let pat_arr = ConstantArray::new(pat, len).into_array();
                    let actual = eval_mask_with_selection(
                        Like::try_new(enc_arr.clone(), pat_arr.clone(), opts)?.into_array(),
                        mask,
                        true,
                    )?;
                    let expected = eval_mask_with_selection(
                        Like::try_new(in_arr.clone(), pat_arr, opts)?.into_array(),
                        mask,
                        false,
                    )?;
                    assert_eq!(
                        actual, expected,
                        "Like mismatch pat={pat} neg={negated} ci={ci} slice={slice:?}"
                    );
                }

                // Compare: all 6 operators.
                for op in [
                    CompareOperator::Eq,
                    CompareOperator::NotEq,
                    CompareOperator::Lt,
                    CompareOperator::Lte,
                    CompareOperator::Gt,
                    CompareOperator::Gte,
                ] {
                    let rhs = ConstantArray::new("https://docs.example.com/Google/guide", len)
                        .into_array();
                    let actual = eval_mask_with_selection(
                        enc_arr.compare(rhs.clone(), op, CompareMode::TOTAL_ORDER)?,
                        mask,
                        true,
                    )?;
                    let expected = eval_mask_with_selection(
                        in_arr.compare(rhs, op, CompareMode::TOTAL_ORDER)?,
                        mask,
                        false,
                    )?;
                    assert_eq!(
                        actual, expected,
                        "Compare mismatch op={op:?} slice={slice:?}"
                    );
                }

                // Between: strict & non-strict bounds.
                let lower = ConstantArray::new("https://cdn.example.com/", len).into_array();
                let upper = ConstantArray::new("https://shop.example.com/z", len).into_array();
                let opts = BetweenOptions {
                    lower_strict: StrictComparison::NonStrict,
                    upper_strict: StrictComparison::Strict,
                };
                let actual = eval_mask_with_selection(
                    enc_arr
                        .clone()
                        .between(lower.clone(), upper.clone(), opts.clone())?,
                    mask,
                    true,
                )?;
                let expected = eval_mask_with_selection(
                    in_arr.clone().between(lower, upper, opts)?,
                    mask,
                    false,
                )?;
                assert_eq!(actual, expected, "Between mismatch slice={slice:?}");
            }
        }
    }

    // Defensive check: mismatched selection mask length is ignored safely.
    let input = sample_nullable().into_array();
    let encoded = compress_frse(&input, &mut ctx)?.into_array();
    let wrong_mask = Mask::new_false(input.len() + 3);
    let mut mismatched_ctx = SESSION
        .create_execution_ctx()
        .with_selection_mask(wrong_mask);
    let pat = ConstantArray::new("%US%", input.len()).into_array();
    let actual = Like::try_new(encoded, pat.clone(), LikeOptions::default())?.into_array();
    let expected = Like::try_new(input, pat, LikeOptions::default())?.into_array();
    assert_arrays_eq!(actual, expected, &mut mismatched_ctx);

    Ok(())
}
