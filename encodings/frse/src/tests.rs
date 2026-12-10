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
use vortex_array::aggregate_fn::fns::is_constant::is_constant;
use vortex_array::aggregate_fn::fns::min_max::min_max;
use vortex_array::aggregate_fn::fns::uncompressed_size_in_bytes::uncompressed_size_in_bytes;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::Dict;
use vortex_array::arrays::FilterArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::ScalarFnArray;
use vortex_array::arrays::VarBinArray;
use vortex_array::arrays::VarBinView;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::dict::DictArraySlotsExt;
use vortex_array::assert_arrays_eq;
use vortex_array::builders::ArrayBuilder;
use vortex_array::builders::VarBinBuilder;
use vortex_array::builders::VarBinViewBuilder;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::compute::conformance::cast::test_cast_conformance;
use vortex_array::compute::conformance::consistency::test_array_consistency;
use vortex_array::compute::conformance::filter::test_filter_conformance;
use vortex_array::compute::conformance::mask::test_mask_conformance;
use vortex_array::compute::conformance::take::test_take_conformance;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::EmptyOptions;
use vortex_array::scalar_fn::ScalarFnVTableExt;
use vortex_array::scalar_fn::builtin::fill_null::FillNull;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::serde::SerializeOptions;
use vortex_array::serde::SerializedArray;
use vortex_array::validity::Validity;
use vortex_buffer::BitBuffer;
use vortex_buffer::Buffer;
use vortex_buffer::BufferAllocatorRef;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_functions::between::BetweenOptions;
use vortex_functions::between::StrictComparison;
use vortex_functions::builtins::ArrayFunctions;
use vortex_functions::byte_length::ByteLength;
use vortex_functions::is_null::IsNull;
use vortex_functions::like::Like;
use vortex_functions::like::LikeOptions;
use vortex_functions::list_contains::InList;
use vortex_functions::list_contains::ListContains;
use vortex_functions::lower::Lower;
use vortex_functions::strpos::Strpos;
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

#[test]
fn test_mask_stays_frse_and_matches_canonical() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    for input in [sample_urls().into_array(), sample_nullable().into_array()] {
        let encoded = compress_frse(&input, &mut ctx)?.into_array();
        test_mask_conformance(&encoded, &mut ctx);

        let keep: Vec<bool> = (0..input.len()).map(|i| i % 2 == 0).collect();
        let keep_arr = BoolArray::from_iter(keep).into_array();
        let masked_frse = encoded.mask(keep_arr.clone())?.optimize_ctx(&ctx)?;
        assert!(
            masked_frse.is::<Frse>(),
            "MaskReduce should keep Frse encoding without canonicalizing, got {}",
            masked_frse.encoding_id()
        );
        let masked_expected = input.mask(keep_arr)?.optimize_ctx(&ctx)?;
        assert_arrays_eq!(masked_frse, masked_expected, &mut ctx);

        // MinMax and IsConstant must remain exact after out-of-band MaskReduce.
        let actual_mm = min_max(&masked_frse, &mut ctx, NumericalAggregateOpts::default())?;
        let expected_mm = min_max(
            &masked_expected,
            &mut ctx,
            NumericalAggregateOpts::default(),
        )?;
        assert_eq!(actual_mm, expected_mm);
        assert_eq!(
            is_constant(&masked_frse, &mut ctx)?,
            is_constant(&masked_expected, &mut ctx)?
        );
    }

    // Masking out all rows makes IsConstant true and MinMax null.
    let input = sample_urls().into_array();
    let encoded = compress_frse(&input, &mut ctx)?.into_array();
    let all_false = BoolArray::from_iter(vec![false; input.len()]).into_array();
    let all_masked = encoded.mask(all_false)?.optimize_ctx(&ctx)?;
    assert!(all_masked.is::<Frse>());
    assert!(is_constant(&all_masked, &mut ctx)?);
    assert_eq!(
        min_max(&all_masked, &mut ctx, NumericalAggregateOpts::default())?,
        None
    );

    Ok(())
}

#[test]
fn test_list_contains_and_in_list_pushdown() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();

    // Build both WholeDictionary (default) and Framed (whole_dictionary=false) blocks.
    let low_card: Vec<Option<&str>> = (0..128)
        .map(|i| match i % 5 {
            0 => Some("us-east-1"),
            1 => Some("eu-west-1"),
            2 => None,
            3 => Some("ap-south-1"),
            _ => Some("sa-east-1"),
        })
        .collect();
    let raw_nullable = VarBinViewArray::from_iter_nullable_str(low_card).into_array();
    let raw_non_null = sample_urls().into_array();

    let elem_dtype = DType::Utf8(Nullability::Nullable);
    let lists = [
        Scalar::list(
            elem_dtype.clone(),
            vec![
                Scalar::utf8("us-east-1", Nullability::Nullable),
                Scalar::utf8("ap-south-1", Nullability::Nullable),
            ],
            Nullability::NonNullable,
        ),
        Scalar::list(
            elem_dtype.clone(),
            vec![
                Scalar::utf8("us-east-1", Nullability::Nullable),
                Scalar::null(elem_dtype.clone()),
            ],
            Nullability::NonNullable,
        ),
        Scalar::list(
            elem_dtype.clone(),
            vec![Scalar::utf8("not-present", Nullability::Nullable)],
            Nullability::NonNullable,
        ),
        Scalar::list(elem_dtype.clone(), vec![], Nullability::NonNullable),
        Scalar::list(
            elem_dtype.clone(),
            vec![Scalar::null(elem_dtype)],
            Nullability::NonNullable,
        ),
    ];

    for raw in [&raw_nullable, &raw_non_null] {
        for cfg in [
            CodecConfig::default(),
            CodecConfig::default().with_whole_dictionary(false),
        ] {
            let encoded = frse_compress(raw, cfg, &mut ctx)?;
            let slices: Vec<std::ops::Range<usize>> = if raw.len() >= 10 {
                vec![0..raw.len(), 3..raw.len() - 4]
            } else {
                vec![0..raw.len(), 1..raw.len() - 1]
            };

            for range in slices {
                let enc_slice = encoded.slice(range.clone())?;
                let raw_slice = raw.slice(range)?;
                let len = enc_slice.len();

                for list_scalar in &lists {
                    let list_arr = ConstantArray::new(list_scalar.clone(), len).into_array();

                    // ListContains (ordinary null semantics)
                    let actual_lc = ListContains::try_new(list_arr.clone(), enc_slice.clone())?
                        .into_array()
                        .optimize_ctx(&ctx)?;
                    let expected_lc = ListContains::try_new(list_arr.clone(), raw_slice.clone())?
                        .into_array()
                        .optimize_ctx(&ctx)?;
                    assert_arrays_eq!(actual_lc, expected_lc, &mut ctx);

                    // InList (SQL three-valued null semantics)
                    let actual_in = InList::try_new(enc_slice.clone(), list_arr.clone())?
                        .into_array()
                        .optimize_ctx(&ctx)?;
                    let expected_in = InList::try_new(raw_slice.clone(), list_arr)?
                        .into_array()
                        .optimize_ctx(&ctx)?;
                    assert_arrays_eq!(actual_in, expected_in, &mut ctx);
                }
            }
        }
    }

    Ok(())
}

#[test]
fn test_is_constant_frse() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();

    // Constant non-null (WholeDictionary and Framed).
    let const_input = VarBinViewArray::from_iter_str(vec!["constant-value"; 64]).into_array();
    for cfg in [
        CodecConfig::default(),
        CodecConfig::default().with_whole_dictionary(false),
    ] {
        let encoded = frse_compress(&const_input, cfg, &mut ctx)?;
        assert!(is_constant(&encoded, &mut ctx)?);
    }

    // Non-constant non-null.
    let non_const = sample_urls().into_array();
    let encoded_non_const = compress_frse(&non_const, &mut ctx)?.into_array();
    assert!(!is_constant(&encoded_non_const, &mut ctx)?);

    // Mixed null and identical non-null -> NOT constant.
    let mixed_null =
        VarBinViewArray::from_iter_nullable_str([Some("same"), None, Some("same"), Some("same")])
            .into_array();
    let encoded_mixed = compress_frse(&mixed_null, &mut ctx)?.into_array();
    assert!(!is_constant(&encoded_mixed, &mut ctx)?);

    // Empty array -> NOT constant.
    let empty = VarBinViewArray::from_iter_str(Vec::<&str>::new()).into_array();
    let encoded_empty = compress_frse(&empty, &mut ctx)?.into_array();
    assert!(!is_constant(&encoded_empty, &mut ctx)?);

    // Sliced constant region inside non-constant block.
    let two_runs = VarBinViewArray::from_iter_str(["a", "a", "a", "b", "b"]).into_array();
    let encoded_runs = compress_frse(&two_runs, &mut ctx)?.into_array();
    assert!(is_constant(&encoded_runs.slice(0..3)?, &mut ctx)?);
    assert!(!is_constant(&encoded_runs.slice(1..4)?, &mut ctx)?);

    Ok(())
}

#[rstest]
#[case("https://%cart", false, false)]
#[case("https://%checkout%", false, false)]
#[case("%shop%pay", false, false)]
#[case("%example%checkout%", false, false)]
#[case("https://%.com/%", false, false)]
#[case("https://shop.example.com/products/44_0", false, false)]
#[case("ftp://%_2026.tar.gz", false, false)]
#[case("U_", false, false)]
#[case("%CHECKOUT%pay", true, false)]
#[case("HTTPS://%CART", true, false)]
#[case("https://%cart", false, true)]
#[case("%no_such_segment%anywhere%", false, false)]
#[case("zzz%never_matches", false, false)]
fn test_like_multi_wildcard_and_underscore_parity(
    #[case] pattern: &str,
    #[case] case_insensitive: bool,
    #[case] negated: bool,
) -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let options = LikeOptions {
        negated,
        case_insensitive,
    };

    for raw in [sample_urls().into_array(), sample_nullable().into_array()] {
        for cfg in [
            CodecConfig::default(),
            CodecConfig::default().with_whole_dictionary(false),
        ] {
            let encoded = frse_compress(&raw, cfg, &mut ctx)?;
            for range in [0..raw.len(), 1..raw.len() - 1] {
                let enc_slice = encoded.slice(range.clone())?;
                let raw_slice = raw.slice(range)?;
                let pat = ConstantArray::new(pattern, enc_slice.len()).into_array();
                let actual = Like::try_new(enc_slice, pat.clone(), options)?.into_array();
                let expected = Like::try_new(raw_slice, pat, options)?.into_array();
                assert_arrays_eq!(actual, expected, &mut ctx);
            }
        }
    }
    Ok(())
}

#[test]
fn test_zero_copy_pruning_never_loads_block() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    // Low-cardinality strings encode as uncompressed WholeDictionary, giving O(1) zero-copy
    // borrowed min/max bounds on `FrseBlockRef`.
    let values: Vec<&str> = (0..128)
        .map(|i| match i % 4 {
            0 => "mango",
            1 => "orange",
            2 => "peach",
            _ => "plum",
        })
        .collect();
    let raw = VarBinViewArray::from_iter_str(values).into_array();
    let encoded = compress_frse(&raw, &mut ctx)?.into_array();

    // Helper: fresh deserialized Frse array whose OnceLock block cache is empty.
    let fresh_frse = || -> VortexResult<ArrayRef> {
        let decoded = roundtrip_serde(&encoded)?;
        let view = decoded.as_::<Frse>();
        assert!(view.data().block_if_loaded().is_none());
        Ok(decoded)
    };

    // 1. Compare(Lt) pruned below min ("apple" < "mango")
    let arr = fresh_frse()?;
    let rhs = ConstantArray::new("apple", arr.len()).into_array();
    let actual = arr.compare(rhs.clone(), CompareOperator::Lt, CompareMode::TOTAL_ORDER)?;
    let expected = raw.compare(rhs, CompareOperator::Lt, CompareMode::TOTAL_ORDER)?;
    assert_arrays_eq!(actual, expected, &mut ctx);
    assert!(arr.as_::<Frse>().data().block_if_loaded().is_none());

    // 2. Compare(Gt) pruned above max ("zebra" > "plum")
    let arr = fresh_frse()?;
    let rhs = ConstantArray::new("zebra", arr.len()).into_array();
    let actual = arr.compare(rhs.clone(), CompareOperator::Gt, CompareMode::TOTAL_ORDER)?;
    let expected = raw.compare(rhs, CompareOperator::Gt, CompareMode::TOTAL_ORDER)?;
    assert_arrays_eq!(actual, expected, &mut ctx);
    assert!(arr.as_::<Frse>().data().block_if_loaded().is_none());

    // 3. Between pruned outside [min, max]
    let arr = fresh_frse()?;
    let lower = ConstantArray::new("apricot", arr.len()).into_array();
    let upper = ConstantArray::new("banana", arr.len()).into_array();
    let opts = BetweenOptions {
        lower_strict: StrictComparison::NonStrict,
        upper_strict: StrictComparison::NonStrict,
    };
    let actual = arr
        .clone()
        .between(lower.clone(), upper.clone(), opts.clone())?;
    let expected = raw.clone().between(lower, upper, opts)?;
    assert_arrays_eq!(actual, expected, &mut ctx);
    assert!(arr.as_::<Frse>().data().block_if_loaded().is_none());

    // 4. MinMax zero-copy from FrseBlockRef
    let arr = fresh_frse()?;
    let actual_mm = min_max(&arr, &mut ctx, NumericalAggregateOpts::default())?;
    let expected_mm = min_max(&raw, &mut ctx, NumericalAggregateOpts::default())?;
    assert_eq!(actual_mm, expected_mm);
    assert!(arr.as_::<Frse>().data().block_if_loaded().is_none());

    // 5. IsConstant zero-copy from FrseBlockRef
    let arr = fresh_frse()?;
    assert!(!is_constant(&arr, &mut ctx)?);
    assert!(arr.as_::<Frse>().data().block_if_loaded().is_none());

    // 6. ListContains pruned when all needles are out of [min, max]
    let arr = fresh_frse()?;
    let list_scalar = Scalar::list(
        DType::Utf8(Nullability::NonNullable),
        vec![
            Scalar::utf8("apple", Nullability::NonNullable),
            Scalar::utf8("zebra", Nullability::NonNullable),
        ],
        Nullability::NonNullable,
    );
    let list_arr = ConstantArray::new(list_scalar, arr.len()).into_array();
    let actual_lc = ListContains::try_new(list_arr.clone(), arr.clone())?
        .into_array()
        .optimize_ctx(&ctx)?;
    let expected_lc = ListContains::try_new(list_arr, raw.clone())?
        .into_array()
        .optimize_ctx(&ctx)?;
    assert_arrays_eq!(actual_lc, expected_lc, &mut ctx);
    assert!(arr.as_::<Frse>().data().block_if_loaded().is_none());

    // 7. Multi-wildcard Like pruned via prefix on FrseBlockRef
    let arr = fresh_frse()?;
    let pat = ConstantArray::new("zzz%foo", arr.len()).into_array();
    let actual_like = Like::try_new(arr.clone(), pat.clone(), LikeOptions::default())?.into_array();
    let expected_like = Like::try_new(raw, pat, LikeOptions::default())?.into_array();
    assert_arrays_eq!(actual_like, expected_like, &mut ctx);
    assert!(arr.as_::<Frse>().data().block_if_loaded().is_none());

    Ok(())
}

fn whole_dict_mixed_strings(n: usize) -> VarBinViewArray {
    // Mix of empty, <=12B inline (1B, 12B), and >12B out-of-line (13B, long URLs).
    let palette = [
        "",
        "A",
        "twelve_bytes",
        "thirteenBytes",
        "https://service.example.com/v1/checkout/ERROR",
        "https://service.example.com/v1/payments/WARN",
    ];
    let values: Vec<&str> = (0..n).map(|i| palette[i % palette.len()]).collect();
    VarBinViewArray::from_iter_str(values)
}

fn whole_dict_nullable_strings(n: usize) -> VarBinViewArray {
    let palette = [
        Some("INFO"),
        None,
        Some(""),
        Some("twelve_bytes"),
        Some("https://service.example.com/v1/orders/FAILED"),
        None,
    ];
    let values: Vec<Option<&str>> = (0..n).map(|i| palette[i % palette.len()]).collect();
    VarBinViewArray::from_iter_nullable_str(values)
}

#[test]
fn test_whole_dictionary_scalar_fn_pushdown_nullable_and_non_strict() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let raw_null = whole_dict_nullable_strings(128).into_array();
    let enc_null = compress_frse(&raw_null, &mut ctx)?.into_array();

    // Sliced + nullable WholeDictionary with nulls: strict `Lower` pushes down, non-strict
    // `FillNull` / `IsNull` do NOT push down when nulls exist, and all match canonical.
    for range in [0..128, 7..115] {
        let enc_slice = enc_null.slice(range.clone())?.optimize_ctx(&SESSION)?;
        let raw_slice = raw_null.slice(range)?;

        let lowered_null =
            ScalarFnArray::try_new(Lower.bind(EmptyOptions), vec![enc_slice.clone()])?
                .into_array()
                .optimize_ctx(&SESSION)?;
        assert!(lowered_null.is::<Dict>());
        let expected_lower_null =
            ScalarFnArray::try_new(Lower.bind(EmptyOptions), vec![raw_slice.clone()])?.into_array();
        assert_arrays_eq!(lowered_null, expected_lower_null, &mut ctx);

        let fallback = ConstantArray::new("FALLBACK", enc_slice.len()).into_array();
        let filled = ScalarFnArray::try_new(
            FillNull.bind(EmptyOptions),
            vec![enc_slice.clone(), fallback.clone()],
        )?
        .into_array()
        .optimize_ctx(&SESSION)?;
        assert!(
            !filled.is::<Dict>(),
            "non-strict FillNull must not push down over nullable codes with nulls"
        );
        let expected_filled = ScalarFnArray::try_new(
            FillNull.bind(EmptyOptions),
            vec![raw_slice.clone(), fallback],
        )?
        .into_array();
        assert_arrays_eq!(filled, expected_filled, &mut ctx);

        let is_null = ScalarFnArray::try_new(IsNull.bind(EmptyOptions), vec![enc_slice])?
            .into_array()
            .optimize_ctx(&SESSION)?;
        assert!(!is_null.is::<Dict>());
        let expected_is_null =
            ScalarFnArray::try_new(IsNull.bind(EmptyOptions), vec![raw_slice])?.into_array();
        assert_arrays_eq!(is_null, expected_is_null, &mut ctx);
    }

    // Nullable WholeDictionary with AllValid validity: non-strict `IsNull` can safely push down.
    let raw = whole_dict_mixed_strings(128).into_array();
    let raw_all_valid_nullable = raw
        .cast(DType::Utf8(Nullability::Nullable))?
        .execute::<VarBinViewArray>(&mut ctx)?
        .into_array();
    let enc_all_valid_nullable = compress_frse(&raw_all_valid_nullable, &mut ctx)?.into_array();
    let is_null_av =
        ScalarFnArray::try_new(IsNull.bind(EmptyOptions), vec![enc_all_valid_nullable])?
            .into_array()
            .optimize_ctx(&SESSION)?;
    let expected_is_null_av =
        ScalarFnArray::try_new(IsNull.bind(EmptyOptions), vec![raw_all_valid_nullable])?
            .into_array();
    assert_arrays_eq!(is_null_av, expected_is_null_av, &mut ctx);

    Ok(())
}

#[test]
fn test_whole_dictionary_scalar_fn_pushdown_and_native_bypass() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let raw = whole_dict_mixed_strings(128).into_array();
    let encoded = compress_frse(&raw, &mut ctx)?;
    assert!(encoded.data().block()?.as_whole_dictionary().is_some());
    let encoded_arr = encoded.into_array();

    // 1. Non-native unary ScalarFn (`Lower`) pushes down to DictArray over unique values.
    let lowered = ScalarFnArray::try_new(Lower.bind(EmptyOptions), vec![encoded_arr.clone()])?
        .into_array()
        .optimize_ctx(&SESSION)?;
    assert!(
        lowered.is::<Dict>(),
        "expected Lower(WholeDictionary Frse) to rewrite to Dict, got {}",
        lowered.encoding_id()
    );
    assert_eq!(lowered.as_::<Dict>().codes().dtype().as_ptype(), PType::U8);
    let expected_lower =
        ScalarFnArray::try_new(Lower.bind(EmptyOptions), vec![raw.clone()])?.into_array();
    assert_arrays_eq!(lowered, expected_lower, &mut ctx);

    // 2. Non-native binary ScalarFn (`Strpos` with constant needle) pushes down to DictArray.
    let needle = ConstantArray::new("example", raw.len()).into_array();
    let pos = ScalarFnArray::try_new(
        Strpos.bind(EmptyOptions),
        vec![encoded_arr.clone(), needle.clone()],
    )?
    .into_array()
    .optimize_ctx(&SESSION)?;
    assert!(pos.is::<Dict>());
    let expected_pos =
        ScalarFnArray::try_new(Strpos.bind(EmptyOptions), vec![raw.clone(), needle])?.into_array();
    assert_arrays_eq!(pos, expected_pos, &mut ctx);

    // 3. Cast: nullability-only cast stays Frse without rewriting to Dict.
    let cast_null = encoded_arr
        .cast(DType::Utf8(Nullability::Nullable))?
        .optimize_ctx(&SESSION)?;
    assert!(cast_null.is::<Frse>());
    assert_arrays_eq!(
        cast_null,
        raw.cast(DType::Utf8(Nullability::Nullable))?,
        &mut ctx
    );

    // 4. Native Frse scalar fns (Like, Compare, ByteLength) MUST NOT be intercepted into Dict.
    let pat = ConstantArray::new("%example%", raw.len()).into_array();
    let like_opt = Like::try_new(encoded_arr.clone(), pat, LikeOptions::default())?
        .into_array()
        .optimize_ctx(&SESSION)?;
    assert!(!like_opt.is::<Dict>());

    let rhs = ConstantArray::new("A", raw.len()).into_array();
    let cmp_opt = encoded_arr
        .compare(rhs, CompareOperator::Eq, CompareMode::TOTAL_ORDER)?
        .optimize_ctx(&SESSION)?;
    assert!(!cmp_opt.is::<Dict>());

    let bl_opt = ScalarFnArray::try_new(ByteLength.bind(EmptyOptions), vec![encoded_arr])?
        .into_array()
        .optimize_ctx(&SESSION)?;
    assert!(!bl_opt.is::<Dict>());

    // 5. Framed block (non-WholeDictionary) does not trigger WholeDictionary pushdown.
    let framed_cfg = CodecConfig::default().with_whole_dictionary(false);
    let framed = frse_compress(&raw, framed_cfg, &mut ctx)?;
    assert!(
        framed
            .as_::<Frse>()
            .data()
            .block()?
            .as_whole_dictionary()
            .is_none()
    );
    let framed_lower = ScalarFnArray::try_new(Lower.bind(EmptyOptions), vec![framed])?
        .into_array()
        .optimize_ctx(&SESSION)?;
    assert!(!framed_lower.is::<Dict>());
    assert_arrays_eq!(framed_lower, expected_lower, &mut ctx);

    Ok(())
}

#[test]
fn test_whole_dictionary_filter_and_take_dict_fast_path() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let raw = whole_dict_nullable_strings(256).into_array();
    let encoded = compress_frse(&raw, &mut ctx)?;
    assert!(encoded.data().block()?.as_whole_dictionary().is_some());
    let encoded_arr = encoded.into_array();

    // 1. Filter with true_count > dict_count (both high-selectivity >= 25% and sparse < 25%).
    for stride in [2usize, 8usize] {
        let mask = Mask::from(BitBuffer::from_iter((0..256).map(|i| i % stride == 0)));
        for range in [0..256, 5..240] {
            let enc_slice = encoded_arr.slice(range.clone())?.optimize_ctx(&SESSION)?;
            let raw_slice = raw.slice(range.clone())?;
            let sub_mask = mask.slice(range);
            let filtered = FilterArray::try_new(enc_slice, sub_mask.clone())?
                .into_array()
                .execute::<ArrayRef>(&mut ctx)?;
            assert!(
                filtered.is::<Dict>(),
                "expected Filter(WholeDictionary) with {} rows to return Dict, got {}",
                sub_mask.true_count(),
                filtered.encoding_id()
            );
            let expected = FilterArray::try_new(raw_slice, sub_mask)?.into_array();
            assert_arrays_eq!(filtered, expected, &mut ctx);
        }
    }

    // 2. Very selective filter (true_count <= dict_count and < 64) decodes to VarBinView.
    let tiny_mask = Mask::from(BitBuffer::from_iter((0..256).map(|i| i == 3 || i == 100)));
    let tiny_filtered = FilterArray::try_new(encoded_arr.clone(), tiny_mask.clone())?
        .into_array()
        .execute::<ArrayRef>(&mut ctx)?;
    assert!(tiny_filtered.is::<VarBinView>());
    let expected_tiny = FilterArray::try_new(raw.clone(), tiny_mask)?.into_array();
    assert_arrays_eq!(tiny_filtered, expected_tiny, &mut ctx);

    // 3. Filter with > 256 dictionary entries uses u16 codes.
    let large_dict_vals: Vec<String> = (0..1024)
        .map(|i| format!("entry_{:04}_payload", i % 300))
        .collect();
    let raw_u16 = VarBinViewArray::from_iter_str(large_dict_vals).into_array();
    let enc_u16 = compress_frse(&raw_u16, &mut ctx)?;
    assert!(enc_u16.data().block()?.as_whole_dictionary().is_some());
    let mask_u16 = Mask::from(BitBuffer::from_iter((0..1024).map(|i| i % 2 == 0)));
    let filtered_u16 = FilterArray::try_new(enc_u16.into_array(), mask_u16.clone())?
        .into_array()
        .execute::<ArrayRef>(&mut ctx)?;
    assert!(filtered_u16.is::<Dict>());
    assert_eq!(
        filtered_u16.as_::<Dict>().codes().dtype().as_ptype(),
        PType::U16
    );
    let expected_u16 = FilterArray::try_new(raw_u16, mask_u16)?.into_array();
    assert_arrays_eq!(filtered_u16, expected_u16, &mut ctx);

    // 4. Take with indices.len() > dict_count returns DictArray (non-null and nullable indices).
    let non_null_indices =
        PrimitiveArray::from_iter((0..32u32).map(|i| (i * 7) % 200)).into_array();
    let nullable_indices = PrimitiveArray::new(
        Buffer::from_iter((0..32u32).map(|i| (i * 5) % 200)),
        Validity::from_iter((0..32).map(|i| i % 4 != 0)),
    )
    .into_array();
    for indices in [non_null_indices, nullable_indices] {
        for range in [0..256, 10..240] {
            let enc_slice = encoded_arr.slice(range.clone())?.optimize_ctx(&SESSION)?;
            let raw_slice = raw.slice(range)?;
            let taken = enc_slice
                .take(indices.clone())?
                .execute::<ArrayRef>(&mut ctx)?;
            assert!(
                taken.is::<Dict>(),
                "expected Take(WholeDictionary) with {} indices to return Dict, got {}",
                indices.len(),
                taken.encoding_id()
            );
            let expected = raw_slice.take(indices.clone())?;
            assert_arrays_eq!(taken, expected, &mut ctx);
        }
    }

    // 5. Take with indices.len() <= dict_count decodes directly to VarBinView.
    let small_indices = PrimitiveArray::from_iter([0u32, 5, 17]).into_array();
    let small_taken = encoded_arr
        .take(small_indices.clone())?
        .execute::<ArrayRef>(&mut ctx)?;
    assert!(small_taken.is::<VarBinView>());
    let expected_small_taken = raw.take(small_indices)?;
    assert_arrays_eq!(small_taken, expected_small_taken, &mut ctx);

    Ok(())
}

#[test]
fn test_whole_dictionary_zero_expansion_canonical() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let raw = whole_dict_mixed_strings(512).into_array();
    let encoded = compress_frse(&raw, &mut ctx)?;
    let dict_bytes_len = encoded
        .data()
        .block()?
        .as_whole_dictionary()
        .ok_or_else(|| vortex_err!("low-cardinality strings should encode as WholeDictionary"))?
        .dictionary_data()
        .len();
    let encoded_arr = encoded.into_array();

    // Unsliced + sliced + empty slice.
    for range in [0..512, 13..401, 50..50] {
        let enc_slice = encoded_arr.slice(range.clone())?;
        let raw_slice = raw.slice(range.clone())?;
        let canonical = enc_slice.execute::<VarBinViewArray>(&mut ctx)?;
        assert_arrays_eq!(canonical.clone().into_array(), raw_slice, &mut ctx);
        if !range.is_empty() {
            let total_buf_bytes: usize = canonical.data_buffers().iter().map(|b| b.len()).sum();
            assert_eq!(
                total_buf_bytes, dict_bytes_len,
                "zero-expansion canonicalization should share the dictionary buffer without duplicating strings"
            );
        }
    }

    // Nullable WholeDictionary parity.
    let raw_null = whole_dict_nullable_strings(256).into_array();
    let enc_null = compress_frse(&raw_null, &mut ctx)?.into_array();
    for range in [0..256, 9..200] {
        let canonical = enc_null
            .slice(range.clone())?
            .execute::<VarBinViewArray>(&mut ctx)?;
        assert_arrays_eq!(canonical.into_array(), raw_null.slice(range)?, &mut ctx);
    }

    // Framed fallback parity.
    let framed_cfg = CodecConfig::default().with_whole_dictionary(false);
    let framed = frse_compress(&raw, framed_cfg, &mut ctx)?;
    let framed_canonical = framed.execute::<VarBinViewArray>(&mut ctx)?;
    assert_arrays_eq!(framed_canonical.into_array(), raw, &mut ctx);

    Ok(())
}

#[test]
fn test_whole_dictionary_cached_dict_buffer_shared_across_ops() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();

    // 2500 rows (> 2 * UNPACK_CHUNK_LEN) with long (>12 byte) strings so dictionary buffers are
    // non-empty and chunked unpacking crosses multiple 1024-row chunk boundaries.
    let n = 2500usize;
    let utf8_raw = VarBinViewArray::from_iter_nullable_str((0..n).map(|i| {
        if i % 11 == 0 {
            None
        } else {
            Some(format!("dictionary_entry_payload_{:03}", i % 19))
        }
    }))
    .into_array();
    let binary_raw = VarBinViewArray::from_iter_nullable_bin((0..n).map(|i| {
        if i % 13 == 0 {
            None
        } else {
            Some(format!("binary_payload_value_{:03}", i % 23).into_bytes())
        }
    }))
    .into_array();

    for raw in [utf8_raw, binary_raw] {
        let encoded = compress_frse(&raw, &mut ctx)?;
        assert!(encoded.data().block()?.as_whole_dictionary().is_some());
        let encoded_arr = encoded.into_array();

        // First canonicalization populates the cached dictionary buffer.
        let canon1 = encoded_arr.clone().execute::<VarBinViewArray>(&mut ctx)?;
        assert_arrays_eq!(canon1.clone().into_array(), raw, &mut ctx);
        let base_ptr = canon1.data_buffers()[0].as_host().as_ptr();

        // Second canonicalization on a slice crossing chunk boundaries shares the exact buffer.
        let slice_range = 300..2350;
        let enc_slice = encoded_arr
            .slice(slice_range.clone())?
            .optimize_ctx(&SESSION)?;
        let raw_slice = raw.slice(slice_range.clone())?;
        let canon2 = enc_slice.clone().execute::<VarBinViewArray>(&mut ctx)?;
        assert_arrays_eq!(canon2.clone().into_array(), raw_slice, &mut ctx);
        assert_eq!(canon2.data_buffers()[0].as_host().as_ptr(), base_ptr);

        // Filter (dense >= 25%, with both alternating bits and a skipped middle chunk) shares the
        // exact same dictionary ByteBuffer.
        let dense_mask = Mask::from(BitBuffer::from_iter((0..slice_range.len()).map(|i| {
            if (700..1800).contains(&i) {
                false
            } else {
                i % 2 == 0
            }
        })));
        let filtered_dense = FilterArray::try_new(enc_slice.clone(), dense_mask.clone())?
            .into_array()
            .execute::<ArrayRef>(&mut ctx)?;
        assert!(filtered_dense.is::<Dict>());
        let dense_values = filtered_dense
            .as_::<Dict>()
            .values()
            .clone()
            .execute::<VarBinViewArray>(&mut ctx)?;
        assert_eq!(dense_values.data_buffers()[0].as_host().as_ptr(), base_ptr);
        let expected_dense = FilterArray::try_new(raw_slice.clone(), dense_mask)?.into_array();
        assert_arrays_eq!(filtered_dense, expected_dense, &mut ctx);

        // Filter (sparse < 25%, still > dict_count) also shares the exact same dictionary buffer.
        let sparse_mask = Mask::from(BitBuffer::from_iter(
            (0..slice_range.len()).map(|i| i % 20 == 0),
        ));
        let filtered_sparse = FilterArray::try_new(enc_slice.clone(), sparse_mask.clone())?
            .into_array()
            .execute::<ArrayRef>(&mut ctx)?;
        assert!(filtered_sparse.is::<Dict>());
        let sparse_values = filtered_sparse
            .as_::<Dict>()
            .values()
            .clone()
            .execute::<VarBinViewArray>(&mut ctx)?;
        assert_eq!(sparse_values.data_buffers()[0].as_host().as_ptr(), base_ptr);
        let expected_sparse = FilterArray::try_new(raw_slice.clone(), sparse_mask)?.into_array();
        assert_arrays_eq!(filtered_sparse, expected_sparse, &mut ctx);

        // Take (> dict_count) on the slice also shares the exact same dictionary buffer.
        let slice_len =
            u32::try_from(slice_range.len()).map_err(|_| vortex_err!("slice_len overflows u32"))?;
        let take_indices = PrimitiveArray::new(
            Buffer::from_iter((0..64u32).map(|i| (i * 29) % slice_len)),
            Validity::from_iter((0..64).map(|i| i % 5 != 0)),
        )
        .into_array();
        let taken = enc_slice
            .take(take_indices.clone())?
            .execute::<ArrayRef>(&mut ctx)?;
        assert!(taken.is::<Dict>());
        let taken_values = taken
            .as_::<Dict>()
            .values()
            .clone()
            .execute::<VarBinViewArray>(&mut ctx)?;
        assert_eq!(taken_values.data_buffers()[0].as_host().as_ptr(), base_ptr);
        let expected_taken = raw_slice.take(take_indices)?;
        assert_arrays_eq!(taken, expected_taken, &mut ctx);

        // Nullability-preserving cast (via FrseData::clone) also shares the cached dictionary buffer.
        let casted = encoded_arr
            .cast(encoded_arr.dtype().as_nullable())?
            .optimize_ctx(&SESSION)?;
        let canon_cast = casted.execute::<VarBinViewArray>(&mut ctx)?;
        assert_eq!(canon_cast.data_buffers()[0].as_host().as_ptr(), base_ptr);
        assert_arrays_eq!(canon_cast.into_array(), raw, &mut ctx);
    }

    Ok(())
}

#[test]
fn test_like_multi_segment_chaining_parity() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();

    // Build a >128-row corpus crossing 64-row bitmap word boundaries with tricky cases:
    // reversed order, overlapping segments, underscores, escaped wildcards/backslashes,
    // case differences, non-ASCII UTF-8, newlines, duplicates, and nulls.
    let base_rows: Vec<Option<&str>> = vec![
        Some("customer special requests order"),
        Some("customer requests special order"),
        Some("SPECIAL VIP REQUESTS"),
        Some("special\nrequests"),
        Some("abc"),
        Some("abbc"),
        Some("abXbc"),
        Some("a_b_c"),
        Some("axbyc"),
        Some("a1b--c"),
        Some("a12b--c"),
        Some("foo--foo"),
        Some("foo"),
        Some("100%_done%"),
        Some("100XXdoneX"),
        Some("prefix foo%bar mid baz_"),
        Some("prefix fooXbar mid bazX"),
        Some(r"path a\b to c end"),
        Some("path aXb to c end"),
        Some("café et données"),
        Some("CAFÉ ET DONNÉES"),
        Some("données et café"),
        Some("special only no second"),
        Some("only requests here"),
        None,
    ];
    let mut nullable_rows: Vec<Option<String>> = Vec::with_capacity(150);
    let mut non_null_rows: Vec<String> = Vec::with_capacity(150);
    for rep in 0..6usize {
        for (idx, row) in base_rows.iter().enumerate() {
            match row {
                Some(s) => {
                    let v = if rep == 0 {
                        (*s).to_string()
                    } else {
                        format!("{s} #{rep}-{idx}")
                    };
                    nullable_rows.push(Some(v.clone()));
                    non_null_rows.push(v);
                }
                None => {
                    nullable_rows.push(None);
                    non_null_rows.push(format!("filler-row-{rep}-{idx}"));
                }
            }
        }
    }

    let raw_non_null = VarBinViewArray::from_iter_str(non_null_rows).into_array();
    let raw_nullable = VarBinViewArray::from_iter_nullable_str(nullable_rows).into_array();

    let patterns = [
        ("%special%requests%", false, false),
        ("%special%requests%", true, false),
        ("%special%requests%", false, true),
        ("%special%requests%", true, true),
        ("%a%b%c%", false, false),
        ("a%b%c", false, false),
        ("%a_b%c%", false, false),
        ("%ab%bc%", false, false),
        ("%foo%foo%", false, false),
        ("foo%foo", false, false),
        (r"%100\%\_done\%", false, false),
        (r"%foo\%bar%baz\_", false, false),
        (r"%a\\b%c%", false, false),
        ("%café%données%", false, false),
        ("%café%données%", true, false),
        ("%special%never_present_segment%", false, false),
        ("%never_present_segment%special%", false, false),
    ];

    for raw in [raw_non_null, raw_nullable] {
        for cfg in [
            CodecConfig::default(),
            CodecConfig::default().with_whole_dictionary(false),
        ] {
            let encoded = frse_compress(&raw, cfg, &mut ctx)?;
            let n = raw.len();
            for range in [0..n, 1..n - 1, 63..n - 2] {
                let enc_slice = encoded.slice(range.clone())?;
                let raw_slice = raw.slice(range)?;
                for &(pattern, case_insensitive, negated) in &patterns {
                    let options = LikeOptions {
                        negated,
                        case_insensitive,
                    };
                    let pat = ConstantArray::new(pattern, enc_slice.len()).into_array();
                    let actual =
                        Like::try_new(enc_slice.clone(), pat.clone(), options)?.into_array();
                    let expected = Like::try_new(raw_slice.clone(), pat, options)?.into_array();
                    assert_arrays_eq!(actual, expected, &mut ctx);
                }
            }
        }
    }

    Ok(())
}

#[test]
fn test_whole_dictionary_sparse_filter_and_take_trusted_parity() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let n_rows = 2048usize;
    let dict_size = 512usize;
    let raw = VarBinViewArray::from_iter_nullable_str((0..n_rows).map(|i| {
        if i % 37 == 0 {
            None
        } else {
            Some(format!(
                "trusted_dict_entry_{:04}_payload_value",
                i % dict_size
            ))
        }
    }))
    .into_array();
    let encoded = compress_frse(&raw, &mut ctx)?.into_array();
    // Roundtrip through wire bytes so the block loads via `from_bytes_trusted` with lazy anchors.
    let fresh = || -> VortexResult<ArrayRef> {
        let decoded = roundtrip_serde(&encoded)?;
        assert!(decoded.as_::<Frse>().data().block_if_loaded().is_none());
        Ok(decoded)
    };

    // 1. Sparse filter (true_count = 16 <= dict_size = 512): decodes directly to VarBinView
    // without taking the DictArray path.
    let arr_filter = fresh()?;
    let sparse_mask = Mask::from(BitBuffer::from_iter((0..n_rows).map(|i| i % 128 == 7)));
    assert!(sparse_mask.true_count() <= dict_size);
    let filtered = FilterArray::try_new(arr_filter.clone(), sparse_mask.clone())?
        .into_array()
        .execute::<ArrayRef>(&mut ctx)?;
    assert!(
        filtered.is::<VarBinView>(),
        "sparse filter on WholeDictionary should decode directly to VarBinView"
    );
    let expected_filter = FilterArray::try_new(raw.clone(), sparse_mask)?.into_array();
    assert_arrays_eq!(filtered, expected_filter, &mut ctx);
    // Nullable WholeDictionary may include an extra empty-string entry for null rows.
    assert!(
        matches!(
            arr_filter.as_::<Frse>().data().block()?.whole_dictionary_count(),
            Some(c) if c >= dict_size
        ),
        "expected WholeDictionary with at least {dict_size} entries"
    );

    // 2. Sparse take (16 indices <= dict_size = 512), both non-null and nullable indices.
    let non_null_idx =
        PrimitiveArray::from_iter((0..16u32).map(|i| (i * 113 + 5) % 2048)).into_array();
    let nullable_idx = PrimitiveArray::new(
        Buffer::from_iter((0..16u32).map(|i| (i * 97 + 11) % 2048)),
        Validity::from_iter((0..16).map(|i| i % 4 != 0)),
    )
    .into_array();
    for indices in [non_null_idx, nullable_idx] {
        let arr_take = fresh()?;
        let taken = arr_take
            .take(indices.clone())?
            .execute::<ArrayRef>(&mut ctx)?;
        assert!(
            taken.is::<VarBinView>(),
            "sparse take on WholeDictionary should decode directly to VarBinView"
        );
        let expected_take = raw.take(indices)?;
        assert_arrays_eq!(taken, expected_take, &mut ctx);
    }

    // 3. Sliced cast where slice.len() <= dict_size rejects early without dict pushdown.
    let arr_cast = fresh()?;
    let small_slice = arr_cast.slice(10..42)?.optimize_ctx(&SESSION)?;
    let casted = small_slice
        .cast(DType::Utf8(Nullability::Nullable))?
        .optimize_ctx(&SESSION)?;
    assert_arrays_eq!(casted, raw.slice(10..42)?, &mut ctx);

    Ok(())
}

#[test]
fn test_ilike_ascii_pattern_on_non_ascii_haystack_parity() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    // U+212A (Kelvin sign 'K') folds to 'k' and U+017F (long s 'ſ') folds to 's' under Unicode
    // case-folding. Test both WholeDictionary and Framed modes.
    let values = vec![
        "\u{212A}",
        "prefix-\u{212A}-suffix",
        "\u{017F}",
        "prefix-\u{017F}-suffix",
        "plain-k",
        "plain-s",
        "other",
    ];
    let raw = VarBinViewArray::from_iter_str(values).into_array();
    let opts = LikeOptions {
        negated: false,
        case_insensitive: true,
    };

    for whole_dict in [true, false] {
        let cfg = CodecConfig::default().with_whole_dictionary(whole_dict);
        let encoded = frse_compress(&raw, cfg, &mut ctx)?;
        for pat in ["k", "%k%", "s", "%s%"] {
            let pat_arr = ConstantArray::new(pat, raw.len()).into_array();
            let actual = Like::try_new(encoded.clone(), pat_arr.clone(), opts)?
                .into_array()
                .execute::<BoolArray>(&mut ctx)?;
            let expected = Like::try_new(raw.clone(), pat_arr, opts)?
                .into_array()
                .execute::<BoolArray>(&mut ctx)?;
            assert_arrays_eq!(actual.into_array(), expected.into_array(), &mut ctx);
        }
    }

    // Pure-ASCII Framed blocks must execute ILIKE via Frse's LikeKernel (no fallback to None).
    let ascii_raw = VarBinViewArray::from_iter_str(
        (0..128).map(|i| format!("https://Example.COM/Items/{i:04}/Details")),
    )
    .into_array();
    let framed_cfg = CodecConfig::default().with_whole_dictionary(false);
    let ascii_framed = roundtrip_serde(&frse_compress(&ascii_raw, framed_cfg, &mut ctx)?)?;
    assert!(ascii_framed.as_::<Frse>().data().block_if_loaded().is_none());
    let pat_arr = ConstantArray::new("%example.com/items/004%", ascii_raw.len()).into_array();
    let pushed = <Frse as vortex_functions::like::LikeKernel>::like(
        ascii_framed.as_::<Frse>(),
        &pat_arr,
        opts,
        &mut ctx,
    )?
    .expect("pure-ASCII Framed block must execute ILIKE via Frse LikeKernel");
    assert!(
        ascii_framed
            .as_::<Frse>()
            .data()
            .block()?
            .as_whole_dictionary()
            .is_none()
    );
    let expected = Like::try_new(ascii_raw, pat_arr, opts)?
        .into_array()
        .execute::<BoolArray>(&mut ctx)?;
    assert_arrays_eq!(pushed, expected.into_array(), &mut ctx);

    // Non-ASCII WholeDictionary blocks (both non-ASCII haystack and non-ASCII pattern, nullable
    // and negated) must push Unicode ILIKE onto the D unique dictionary values directly.
    let unicode_wd_values: Vec<Option<&str>> = (0..128)
        .map(|i| match i % 5 {
            0 => Some("prefix-\u{212A}-caf\u{00E9}"),
            1 => Some("prefix-\u{017F}-CAF\u{00C9}"),
            2 => Some("plain-k-value"),
            3 => None,
            _ => Some("other-long-dictionary-entry"),
        })
        .collect();
    let unicode_wd_raw = VarBinViewArray::from_iter_nullable_str(unicode_wd_values).into_array();
    let unicode_wd_enc = frse_compress(&unicode_wd_raw, CodecConfig::default(), &mut ctx)?;
    assert!(
        unicode_wd_enc
            .as_::<Frse>()
            .data()
            .block()?
            .as_whole_dictionary()
            .is_some()
    );
    for negated in [false, true] {
        let ilike_opts = LikeOptions {
            negated,
            case_insensitive: true,
        };
        for pat in ["%k%", "%caf\u{00E9}%", "%CAF\u{00C9}%"] {
            let pat_arr = ConstantArray::new(pat, unicode_wd_raw.len()).into_array();
            let pushed = <Frse as vortex_functions::like::LikeKernel>::like(
                unicode_wd_enc.as_::<Frse>(),
                &pat_arr,
                ilike_opts,
                &mut ctx,
            )?
            .expect("non-ASCII WholeDictionary block must push ILIKE onto dictionary values");
            let expected = Like::try_new(unicode_wd_raw.clone(), pat_arr, ilike_opts)?
                .into_array()
                .execute::<BoolArray>(&mut ctx)?;
            assert_arrays_eq!(pushed, expected.into_array(), &mut ctx);
        }
    }

    Ok(())
}

#[test]
fn test_whole_dictionary_append_to_builders_with_slices_and_mask() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let raw = whole_dict_nullable_strings(256).into_array();
    let encoded = compress_frse(&raw, &mut ctx)?.into_array();
    assert!(
        encoded
            .as_::<Frse>()
            .data()
            .block()?
            .as_whole_dictionary()
            .is_some()
    );

    // Apply an out-of-band MaskReduce so Vortex validity differs from FRSE's internal validity.
    let extra_mask = Mask::from(BitBuffer::from_iter((0..256).map(|i| i % 7 != 0)));
    let masked_enc = encoded.mask(extra_mask.clone().into_array())?.optimize_ctx(&SESSION)?;
    let masked_raw = raw.mask(extra_mask.into_array())?;

    for range in [0..256, 13..200, 5..12] {
        let enc_slice = masked_enc.slice(range.clone())?.optimize_ctx(&SESSION)?;
        let raw_slice = masked_raw.slice(range)?;

        let mut view_builder = VarBinViewBuilder::with_capacity_in(
            enc_slice.dtype().clone(),
            enc_slice.len(),
            BufferAllocatorRef::static_ref().clone(),
        );
        enc_slice.append_to_builder(&mut view_builder, &mut ctx)?;
        assert_arrays_eq!(view_builder.finish(), raw_slice, &mut ctx);

        let mut bin_builder = VarBinBuilder::<i32>::with_capacity_in(
            enc_slice.dtype().clone(),
            enc_slice.len(),
            BufferAllocatorRef::static_ref(),
        );
        enc_slice.append_to_builder(&mut bin_builder, &mut ctx)?;
        assert_arrays_eq!(bin_builder.finish(), raw_slice, &mut ctx);
    }

    Ok(())
}
