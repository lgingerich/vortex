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
use vortex_aggregates::is_constant::is_constant;
use vortex_aggregates::min_max::min_max;
use vortex_aggregates::uncompressed_size_in_bytes::uncompressed_size_in_bytes;
use vortex_array::arrays::BoolArray;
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
use vortex_array::compute::conformance::mask::test_mask_conformance;
use vortex_array::compute::conformance::take::test_take_conformance;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_array::scalar::Scalar;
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
use vortex_functions::list_contains::InList;
use vortex_functions::list_contains::ListContains;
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
    assert!(!encoded.data().page().has_nulls());
    assert!(encoded.data().page().validity_bitmap().is_none());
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
fn test_zero_copy_pruning_parity() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    // Low-cardinality strings encode as Flat WholeDictionary, giving O(1) zero-copy
    // pruning on `FrsePage::prune()`.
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

    let fresh_frse = || -> VortexResult<ArrayRef> { roundtrip_serde(&encoded) };

    // 1. Compare(Lt) pruned below min ("apple" < "mango")
    let arr = fresh_frse()?;
    assert!(!arr.as_::<Frse>().data().page().prune().might_contain_range(
        std::ops::Bound::Unbounded,
        std::ops::Bound::Excluded(b"apple".as_slice()),
    ));
    let rhs = ConstantArray::new("apple", arr.len()).into_array();
    let actual = arr.compare(rhs.clone(), CompareOperator::Lt, CompareMode::TOTAL_ORDER)?;
    let expected = raw.compare(rhs, CompareOperator::Lt, CompareMode::TOTAL_ORDER)?;
    assert_arrays_eq!(actual, expected, &mut ctx);

    // 2. Compare(Gt) pruned above max ("zebra" > "plum")
    let arr = fresh_frse()?;
    assert!(!arr.as_::<Frse>().data().page().prune().might_contain_range(
        std::ops::Bound::Excluded(b"zebra".as_slice()),
        std::ops::Bound::Unbounded,
    ));
    let rhs = ConstantArray::new("zebra", arr.len()).into_array();
    let actual = arr.compare(rhs.clone(), CompareOperator::Gt, CompareMode::TOTAL_ORDER)?;
    let expected = raw.compare(rhs, CompareOperator::Gt, CompareMode::TOTAL_ORDER)?;
    assert_arrays_eq!(actual, expected, &mut ctx);

    // 3. Between pruned outside [min, max]
    let arr = fresh_frse()?;
    let lower = ConstantArray::new("apricot", arr.len()).into_array();
    let upper = ConstantArray::new("banana", arr.len()).into_array();
    let opts = BetweenOptions {
        lower_strict: StrictComparison::NonStrict,
        upper_strict: StrictComparison::NonStrict,
    };
    let actual = arr.between(lower.clone(), upper.clone(), opts.clone())?;
    let expected = raw.clone().between(lower, upper, opts)?;
    assert_arrays_eq!(actual, expected, &mut ctx);

    // 4. MinMax zero-copy from FrsePage
    let arr = fresh_frse()?;
    let actual_mm = min_max(&arr, &mut ctx, NumericalAggregateOpts::default())?;
    let expected_mm = min_max(&raw, &mut ctx, NumericalAggregateOpts::default())?;
    assert_eq!(actual_mm, expected_mm);

    // 5. IsConstant zero-copy from FrsePage
    let arr = fresh_frse()?;
    assert!(!is_constant(&arr, &mut ctx)?);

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
    let actual_lc = ListContains::try_new(list_arr.clone(), arr)?
        .into_array()
        .optimize_ctx(&ctx)?;
    let expected_lc = ListContains::try_new(list_arr, raw.clone())?
        .into_array()
        .optimize_ctx(&ctx)?;
    assert_arrays_eq!(actual_lc, expected_lc, &mut ctx);

    // 7. Multi-wildcard Like pruned via prefix on FrsePage
    let arr = fresh_frse()?;
    assert!(!arr.as_::<Frse>().data().page().prune().might_contain_like(b"zzz%foo"));
    let pat = ConstantArray::new("zzz%foo", arr.len()).into_array();
    let actual_like = Like::try_new(arr, pat.clone(), LikeOptions::default())?.into_array();
    let expected_like = Like::try_new(raw, pat, LikeOptions::default())?.into_array();
    assert_arrays_eq!(actual_like, expected_like, &mut ctx);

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
            .page()
            .whole_dictionary()
            .is_none()
    );
    let expected = Like::try_new(ascii_raw, pat_arr, opts)?
        .into_array()
        .execute::<BoolArray>(&mut ctx)?;
    assert_arrays_eq!(pushed, expected.into_array(), &mut ctx);


    Ok(())
}

fn validate_vbv(vbv: &VarBinViewArray, ctx: &mut ExecutionCtx) -> VortexResult<()> {
    use std::sync::Arc;

    use vortex_array::arrays::varbinview::BinaryView;
    use vortex_array::arrays::varbinview::VarBinViewData;
    use vortex_buffer::Buffer;
    use vortex_buffer::ByteBuffer;

    let buffers: Arc<[ByteBuffer]> = vbv
        .data_buffers()
        .iter()
        .map(|b| b.as_host().clone())
        .collect::<Vec<_>>()
        .into();
    let views = Buffer::<BinaryView>::from_byte_buffer(vbv.views_handle().as_host().clone());
    VarBinViewData::validate(&views, &buffers, vbv.dtype(), &vbv.validity()?, ctx)
}

#[test]
fn test_canonicalize_whole_dict_flat_zero_copy_and_sliced() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let palette: [Option<&str>; 6] = [
        Some("short"),
        Some("exact12bytes"),
        Some("this-is-a-long-outlined-dictionary-entry-alpha"),
        None,
        Some(""),
        Some("another-long-outlined-dictionary-entry-beta-1234"),
    ];
    let values: Vec<Option<&str>> = (0..256).map(|i| palette[i % palette.len()]).collect();
    let raw = VarBinArray::from_iter(values, DType::Utf8(Nullability::Nullable)).into_array();

    let cfg = CodecConfig::default().with_whole_dictionary(true);
    let encoded = frse_compress(&raw, cfg, &mut ctx)?
        .try_downcast::<Frse>()
        .map_err(|a| vortex_err!("expected Frse, got {}", a.encoding_id()))?;
    let wd = encoded
        .data()
        .page()
        .whole_dictionary()
        .expect("expected WholeDictionary page");
    let flat_range = wd
        .flat_bytes_range()
        .expect("expected Flat WholeDictionary for small palette");
    let expected_ptr = unsafe { encoded.data().wire_bytes().as_ptr().add(flat_range.start) };

    // Unsliced canonicalization must zero-copy slice wire_bytes into buffer 0.
    let canonical = encoded
        .clone()
        .into_array()
        .execute::<VarBinViewArray>(&mut ctx)?;
    assert_eq!(canonical.data_buffers().len(), 1);
    assert_eq!(
        canonical.data_buffers()[0].as_host().as_ptr(),
        expected_ptr,
        "Flat WholeDictionary canonicalization must zero-copy slice wire_bytes"
    );
    assert_eq!(canonical.data_buffers()[0].len(), flat_range.len());
    validate_vbv(&canonical, &mut ctx)?;
    assert_arrays_eq!(canonical.into_array(), raw, &mut ctx);

    // Sliced canonicalization must also zero-copy slice wire_bytes.
    let sliced_raw = raw.slice(7..193)?;
    let sliced_enc = encoded.into_array().slice(7..193)?.optimize_ctx(&ctx)?;
    assert!(sliced_enc.is::<Frse>());
    let sliced_canonical = sliced_enc.execute::<VarBinViewArray>(&mut ctx)?;
    assert_eq!(sliced_canonical.data_buffers().len(), 1);
    assert_eq!(
        sliced_canonical.data_buffers()[0].as_host().as_ptr(),
        expected_ptr
    );
    validate_vbv(&sliced_canonical, &mut ctx)?;
    assert_arrays_eq!(sliced_canonical.into_array(), sliced_raw, &mut ctx);

    // All-inlined (<= 12B) Flat WholeDictionary must emit zero data buffers.
    let short_palette: [Option<&str>; 5] = [Some("US"), Some("DE"), None, Some(""), Some("123456789012")];
    let short_values: Vec<Option<&str>> = (0..128)
        .map(|i| short_palette[i % short_palette.len()])
        .collect();
    let short_raw =
        VarBinArray::from_iter(short_values, DType::Utf8(Nullability::Nullable)).into_array();
    let short_enc = frse_compress(&short_raw, cfg, &mut ctx)?
        .try_downcast::<Frse>()
        .map_err(|a| vortex_err!("expected Frse, got {}", a.encoding_id()))?;
    assert!(
        short_enc
            .data()
            .page()
            .whole_dictionary()
            .and_then(|wd| wd.flat_bytes_range())
            .is_some()
    );
    let short_canonical = short_enc
        .into_array()
        .execute::<VarBinViewArray>(&mut ctx)?;
    assert!(
        short_canonical.data_buffers().is_empty(),
        "all <= 12B Flat WholeDictionary should not attach a data buffer"
    );
    validate_vbv(&short_canonical, &mut ctx)?;
    assert_arrays_eq!(short_canonical.into_array(), short_raw, &mut ctx);
    Ok(())
}

#[test]
fn test_canonicalize_whole_dict_compact_and_sliced() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let dict: Vec<String> = (0..80)
        .map(|i| format!("https://news.example.org/2026/04/05/article-{i:03}?ref=home&page={}", i % 7))
        .collect();
    let mut values: Vec<Option<&str>> = Vec::with_capacity(512);
    for i in 0..512 {
        if i % 17 == 0 {
            values.push(None);
        } else if i % 11 == 0 {
            values.push(Some("tiny"));
        } else {
            values.push(Some(dict[i % dict.len()].as_str()));
        }
    }
    let total_expanded_bytes: usize = values.iter().filter_map(|v| v.map(str::len)).sum();
    let raw = VarBinArray::from_iter(values, DType::Utf8(Nullability::Nullable)).into_array();

    let cfg = CodecConfig::default().with_whole_dictionary(true);
    let encoded = frse_compress(&raw, cfg, &mut ctx)?
        .try_downcast::<Frse>()
        .map_err(|a| vortex_err!("expected Frse, got {}", a.encoding_id()))?;
    let wd = encoded
        .data()
        .page()
        .whole_dictionary()
        .expect("expected WholeDictionary page");
    assert!(
        wd.flat_bytes_range().is_none(),
        "expected compact WholeDictionary encoding for shared-prefix URL dictionary"
    );

    let canonical = encoded
        .clone()
        .into_array()
        .execute::<VarBinViewArray>(&mut ctx)?;
    assert_eq!(canonical.data_buffers().len(), 1);
    assert!(
        canonical.data_buffers()[0].len() < total_expanded_bytes / 2,
        "compact WholeDictionary should materialize dictionary once instead of expanding N times"
    );
    validate_vbv(&canonical, &mut ctx)?;
    assert_arrays_eq!(canonical.into_array(), raw, &mut ctx);

    let sliced_raw = raw.slice(13..300)?;
    let sliced_enc = encoded.into_array().slice(13..300)?.optimize_ctx(&ctx)?;
    assert!(sliced_enc.is::<Frse>());
    let sliced_canonical = sliced_enc.execute::<VarBinViewArray>(&mut ctx)?;
    validate_vbv(&sliced_canonical, &mut ctx)?;
    assert_arrays_eq!(sliced_canonical.into_array(), sliced_raw, &mut ctx);
    Ok(())
}

#[test]
fn test_canonicalize_framed_views_inline_outlined_nulls_and_sliced() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let cfg = CodecConfig::default().with_whole_dictionary(false);

    // 1. All <= 12B strings + nulls in a Framed page.
    let short_owned: Vec<Option<String>> = (0..300)
        .map(|i| {
            if i % 9 == 0 {
                None
            } else if i % 7 == 0 {
                Some(String::new())
            } else {
                Some(format!("k-{i:04}-12345"))
            }
        })
        .collect();
    let short_raw = VarBinArray::from_iter(
        short_owned.iter().map(|v| v.as_deref()),
        DType::Utf8(Nullability::Nullable),
    )
    .into_array();
    let short_enc = frse_compress(&short_raw, cfg, &mut ctx)?
        .try_downcast::<Frse>()
        .map_err(|a| vortex_err!("expected Frse, got {}", a.encoding_id()))?;
    assert!(short_enc.data().page().whole_dictionary().is_none());
    let short_canonical = short_enc
        .into_array()
        .execute::<VarBinViewArray>(&mut ctx)?;
    validate_vbv(&short_canonical, &mut ctx)?;
    assert_arrays_eq!(short_canonical.into_array(), short_raw, &mut ctx);

    // 2. Mixed <= 12B + > 12B + nulls in a Framed page (> 256 rows).
    let mixed_owned: Vec<Option<String>> = (0..300)
        .map(|i| match i % 5 {
            0 => None,
            1 => Some(format!("short-{i:03}")),
            2 => Some("exact12bytes".to_string()),
            3 => Some(format!("item-{i:04}-payload-end")),
            _ => Some(format!("13bytes-{i:05}")),
        })
        .collect();
    let mixed_raw = VarBinArray::from_iter(
        mixed_owned.iter().map(|v| v.as_deref()),
        DType::Utf8(Nullability::Nullable),
    )
    .into_array();
    let mixed_enc = frse_compress(&mixed_raw, cfg, &mut ctx)?
        .try_downcast::<Frse>()
        .map_err(|a| vortex_err!("expected Frse, got {}", a.encoding_id()))?;
    assert!(mixed_enc.data().page().whole_dictionary().is_none());

    let mixed_canonical = mixed_enc
        .clone()
        .into_array()
        .execute::<VarBinViewArray>(&mut ctx)?;
    validate_vbv(&mixed_canonical, &mut ctx)?;
    assert_arrays_eq!(mixed_canonical.into_array(), mixed_raw, &mut ctx);

    // 3. Sliced Framed page.
    let slice_range = 19..283;
    let sliced_raw = mixed_raw.slice(slice_range.clone())?;
    let sliced_enc = mixed_enc
        .into_array()
        .slice(slice_range)?
        .optimize_ctx(&ctx)?;
    assert!(sliced_enc.is::<Frse>());
    let sliced_canonical = sliced_enc.execute::<VarBinViewArray>(&mut ctx)?;
    validate_vbv(&sliced_canonical, &mut ctx)?;
    assert_arrays_eq!(sliced_canonical.into_array(), sliced_raw, &mut ctx);
    Ok(())
}

#[test]
fn test_byte_length_large_whole_dict_and_framed() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let byte_len = |arr: &ArrayRef| -> VortexResult<ArrayRef> {
        Ok(ScalarFnArray::try_new(ByteLength.bind(EmptyOptions), vec![arr.clone()])?.into_array())
    };

    // > 2048 rows to exercise full-range byte_lengths_range across many 64-row groups.
    let rows: Vec<Option<String>> = (0..2500)
        .map(|i| match i % 7 {
            0 => None,
            1 => Some(String::new()),
            2 => Some(format!("short-{}", i % 11)),
            _ => Some(format!(
                "https://cdn.example.com/assets/v{}/bundle-{:04}.js",
                i % 5,
                i % 40
            )),
        })
        .collect();
    let raw = VarBinArray::from_iter(
        rows.iter().map(|s| s.as_deref()),
        DType::Utf8(Nullability::Nullable),
    )
    .into_array();

    for cfg in [
        CodecConfig::default(),
        CodecConfig::default().with_whole_dictionary(false),
    ] {
        let encoded = frse_compress(&raw, cfg, &mut ctx)?;
        assert!(encoded.is::<Frse>());
        assert_arrays_eq!(byte_len(&encoded)?, byte_len(&raw)?, &mut ctx);

        let sliced_enc = encoded.slice(137..2391)?;
        let sliced_raw = raw.slice(137..2391)?;
        assert_arrays_eq!(byte_len(&sliced_enc)?, byte_len(&sliced_raw)?, &mut ctx);
    }
    Ok(())
}

#[test]
fn test_filter_sparse_and_dense_whole_dict_and_framed() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();

    // 1. Low-cardinality WholeDictionary (inline + outlined + nulls)
    let wd_rows: Vec<Option<String>> = (0..600)
        .map(|i| match i % 10 {
            0 => None,
            1 => Some(format!("s-{}", i % 3)),
            _ => Some(format!(
                "https://shop.example.com/category/{}/item",
                i % 12
            )),
        })
        .collect();
    let wd_raw = VarBinArray::from_iter(
        wd_rows.iter().map(|s| s.as_deref()),
        DType::Utf8(Nullability::Nullable),
    )
    .into_array();
    let wd_enc = frse_compress(&wd_raw, CodecConfig::default(), &mut ctx)?
        .try_downcast::<Frse>()
        .map_err(|a| vortex_err!("expected Frse, got {}", a.encoding_id()))?;
    assert!(wd_enc.data().page().whole_dictionary().is_some());

    // 2. High-cardinality compact WholeDictionary (many unique long shared-prefix strings)
    let compact_wd_rows: Vec<Option<String>> = (0..1024)
        .map(|i| {
            if i % 19 == 0 {
                None
            } else {
                Some(format!(
                    "https://search.example.com/v2/analytics/event/region-{:02}/session-{:03}",
                    i % 8,
                    i % 120
                ))
            }
        })
        .collect();
    let compact_wd_raw = VarBinArray::from_iter(
        compact_wd_rows.iter().map(|s| s.as_deref()),
        DType::Utf8(Nullability::Nullable),
    )
    .into_array();
    let compact_wd_enc = frse_compress(&compact_wd_raw, CodecConfig::default(), &mut ctx)?
        .try_downcast::<Frse>()
        .map_err(|a| vortex_err!("expected Frse, got {}", a.encoding_id()))?;
    assert!(compact_wd_enc.data().page().whole_dictionary().is_some());

    // 3. Framed page (whole_dictionary disabled)
    let framed_raw = compact_wd_raw.clone();
    let framed_enc = frse_compress(
        &framed_raw,
        CodecConfig::default().with_whole_dictionary(false),
        &mut ctx,
    )?
    .try_downcast::<Frse>()
    .map_err(|a| vortex_err!("expected Frse, got {}", a.encoding_id()))?;
    assert!(framed_enc.data().page().whole_dictionary().is_none());

    let cases: [(&ArrayRef, ArrayRef); 3] = [
        (&wd_raw, wd_enc.into_array()),
        (&compact_wd_raw, compact_wd_enc.into_array()),
        (&framed_raw, framed_enc.into_array()),
    ];

    for (raw, enc) in cases {
        for slice_range in [0..raw.len(), 29..raw.len() - 37] {
            let raw_s = raw.slice(slice_range.clone())?;
            let enc_s = enc.slice(slice_range)?.optimize_ctx(&ctx)?;
            assert!(enc_s.is::<Frse>());
            let n = enc_s.len();

            // Very sparse (< dict_count, ~1%), moderate sparse (~20%), dense (75%)
            let masks = [
                vortex_mask::Mask::from_iter((0..n).map(|i| i % 97 == 0)),
                vortex_mask::Mask::from_iter((0..n).map(|i| i % 5 == 0)),
                vortex_mask::Mask::from_iter((0..n).map(|i| i % 4 != 0)),
            ];

            for mask in masks {
                // Uncached bit_buffer path
                let actual = enc_s
                    .filter(mask.clone())?
                    .execute::<VarBinViewArray>(&mut ctx)?;
                validate_vbv(&actual, &mut ctx)?;
                let expected = raw_s.filter(mask.clone())?;
                assert_arrays_eq!(actual.into_array(), expected, &mut ctx);

                // Pre-cached indices path (mirrors FilterStructRule's prepare_mask_for_reuse)
                let mask_with_indices = mask.clone();
                let _ = mask_with_indices.indices();
                let actual_idx = enc_s
                    .filter(mask_with_indices)?
                    .execute::<VarBinViewArray>(&mut ctx)?;
                validate_vbv(&actual_idx, &mut ctx)?;
                assert_arrays_eq!(actual_idx.into_array(), raw_s.filter(mask.clone())?, &mut ctx);

                // Pre-cached slices path
                let mask_with_slices = mask.clone();
                let _ = mask_with_slices.slices();
                let actual_slc = enc_s
                    .filter(mask_with_slices)?
                    .execute::<VarBinViewArray>(&mut ctx)?;
                validate_vbv(&actual_slc, &mut ctx)?;
                assert_arrays_eq!(actual_slc.into_array(), raw_s.filter(mask)?, &mut ctx);
            }
        }
    }
    Ok(())
}

#[test]
fn test_take_referenced_dedup_whole_dict_and_framed() -> VortexResult<()> {
    use vortex_array::arrays::DictArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;

    let mut ctx = SESSION.create_execution_ctx();

    // 2,048 rows so both unsliced and sliced (len > 1024) exercise `take_referenced`.
    // Include nulls, short inline strings, and long outlined strings.
    let wd_rows: Vec<Option<String>> = (0..2048)
        .map(|i| match i % 13 {
            0 => None,
            1 => Some(format!("s-{}", i % 7)),
            _ => Some(format!(
                "https://cdn.example.com/assets/bucket-{:02}/item-{:03}-payload",
                i % 6,
                i % 64
            )),
        })
        .collect();
    let wd_raw = VarBinArray::from_iter(
        wd_rows.iter().map(|s| s.as_deref()),
        DType::Utf8(Nullability::Nullable),
    )
    .into_array();
    let wd_enc = frse_compress(&wd_raw, CodecConfig::default(), &mut ctx)?
        .try_downcast::<Frse>()
        .map_err(|a| vortex_err!("expected Frse, got {}", a.encoding_id()))?;
    assert!(wd_enc.data().page().whole_dictionary().is_some());

    // Unique-ish long strings forced into Framed mode.
    let framed_rows: Vec<Option<String>> = (0..2048)
        .map(|i| match i % 11 {
            0 => None,
            1 => Some(format!("tiny-{i:04}")),
            _ => Some(format!(
                "https://api.example.org/v3/records/{i:06}/details?region=us-west-2&part={}",
                i % 19
            )),
        })
        .collect();
    let framed_raw = VarBinArray::from_iter(
        framed_rows.iter().map(|s| s.as_deref()),
        DType::Utf8(Nullability::Nullable),
    )
    .into_array();
    let framed_enc = frse_compress(
        &framed_raw,
        CodecConfig::default().with_whole_dictionary(false),
        &mut ctx,
    )?
    .try_downcast::<Frse>()
    .map_err(|a| vortex_err!("expected Frse, got {}", a.encoding_id()))?;
    assert!(framed_enc.data().page().whole_dictionary().is_none());

    let pages: [(&ArrayRef, ArrayRef, bool); 2] = [
        (&wd_raw, wd_enc.into_array(), true),
        (&framed_raw, framed_enc.into_array(), false),
    ];

    for (raw, enc, _is_wd) in pages {
        // Test unsliced (len 2048 >= 1024), large slice (len 1763 >= 1024), and small slice (len 300 < 1024).
        for slice_range in [0..raw.len(), 137..1900, 50..350] {
            let raw_s = raw.slice(slice_range.clone())?;
            let enc_s = enc.slice(slice_range)?.optimize_ctx(&ctx)?;
            assert!(enc_s.is::<Frse>());
            let n = u32::try_from(enc_s.len())?;

            // 1. Sparse unique indices (< n / 4)
            let sparse_count = (n / 10).max(1);
            let sparse_idx =
                PrimitiveArray::from_iter((0..sparse_count).map(|i| (i * 9) % n)).into_array();

            // 2. Heavy duplicates concentrated in a prefix (exercises ReferencedRows::Prefix)
            let prefix_len = 1_500u32;
            let prefix_span = 32u32.min(n);
            let prefix_idx =
                PrimitiveArray::from_iter((0..prefix_len).map(|i| (i * 7) % prefix_span))
                    .into_array();

            // 3. Heavy duplicates on scattered rows (exercises ReferencedRows::Scattered)
            let scattered_span = 24u32.min(n);
            let stride = (n / scattered_span).max(1);
            let scattered_idx = PrimitiveArray::from_iter(
                (0..1_500u32).map(|i| ((i * 5) % scattered_span) * stride % n),
            )
            .into_array();

            // 4. Dense permutation covering every row
            let dense_idx = PrimitiveArray::from_iter((0..n).map(|i| (i * 31) % n)).into_array();

            // 5. Dense with many duplicates per row (len > 2 * n)
            let many_dup_idx =
                PrimitiveArray::from_iter((0..(n * 3)).map(|i| (i * 13) % n)).into_array();

            // 6. Nullable indices with out-of-bounds payloads (u32::MAX) at null positions
            let nullable_scattered = {
                let len = 1_500u32;
                let valid: Vec<bool> = (0..len).map(|i| i % 3 != 0).collect();
                let selected: Vec<u32> = (0..len)
                    .map(|i| ((i * 7) % scattered_span) * stride % n)
                    .collect();
                let values: Buffer<u32> = selected
                    .iter()
                    .zip(&valid)
                    .map(|(&row, &v)| if v { row } else { u32::MAX })
                    .collect();
                PrimitiveArray::new(values, Validity::from_iter(valid)).into_array()
            };

            // 7. Sparse nullable indices with out-of-bounds payloads at null positions
            let nullable_sparse = {
                let len = (n / 12).max(2);
                let valid: Vec<bool> = (0..len).map(|i| i % 2 == 0).collect();
                let values: Buffer<u32> = (0..len)
                    .zip(&valid)
                    .map(|(i, &v)| if v { (i * 7) % n } else { u32::MAX })
                    .collect();
                PrimitiveArray::new(values, Validity::from_iter(valid)).into_array()
            };

            // 8. All-null indices (both sparse and dense)
            let all_null_sparse = PrimitiveArray::new(
                Buffer::from_iter(vec![u32::MAX; 8]),
                Validity::AllInvalid,
            )
            .into_array();
            let all_null_dense = PrimitiveArray::new(
                Buffer::from_iter(vec![u32::MAX; n as usize]),
                Validity::AllInvalid,
            )
            .into_array();

            for indices in [
                sparse_idx,
                prefix_idx,
                scattered_idx.clone(),
                dense_idx,
                many_dup_idx,
                nullable_scattered,
                nullable_sparse,
                all_null_sparse,
                all_null_dense,
            ] {
                let actual = DictArray::try_new(indices.clone(), enc_s.clone())?
                    .into_array()
                    .execute::<VarBinViewArray>(&mut ctx)?;
                validate_vbv(&actual, &mut ctx)?;

                // Build safe in-bounds expected indices for canonical `raw_s.take`.
                let expected = raw_s.take(indices)?;
                assert_arrays_eq!(actual.into_array(), expected, &mut ctx);
            }

            // For large slices (len >= 1024), verify scattered heavy duplicates deduplicated
            // string bytes rather than expanding 1,500 copies.
            if n >= 1024 {
                let scattered_actual = DictArray::try_new(scattered_idx, enc_s)?
                    .into_array()
                    .execute::<VarBinViewArray>(&mut ctx)?;
                let total_buf_bytes: usize = scattered_actual
                    .data_buffers()
                    .iter()
                    .map(|b| b.len())
                    .sum();
                // 24 distinct rows of ~70 bytes is ~1.7 KB; 1,500 un-deduped copies would be > 90 KB.
                assert!(
                    total_buf_bytes < 16 * 1024,
                    "expected deduplicated buffer for scattered heavy duplicates, got {total_buf_bytes} bytes"
                );
            }
        }
    }

    Ok(())
}
