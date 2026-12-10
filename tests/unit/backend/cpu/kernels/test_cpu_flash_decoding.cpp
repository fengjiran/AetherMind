#include "aethermind/backend/cpu/cpu_info.h"
#include "backend/cpu/kernels/attention/attention_a32_kv32_flash_avx2_internal.h"
#include "backend/cpu/kernels/attention/attention_internal.h"
#include "inference/test_malloc_interposer.h"
#include "test_fp_environment_helpers.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <vector>

#include <gtest/gtest.h>

namespace {

using namespace aethermind;

constexpr double kAbsoluteTolerance = 1e-5;
constexpr double kRelativeTolerance = 1e-4;
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

// Scalar prototype for one component. The inputs are already scaled scores,
// so this checks reduction independently of the production dot product.
struct ScalarPartial {
    double maximum = -std::numeric_limits<double>::infinity();
    double denominator = 0.0;
    double numerator = 0.0;
};

ScalarPartial AccumulateScalar(std::span<const double> scores, std::span<const double> values) {
    ScalarPartial partial;
    for (size_t i = 0; i < scores.size(); ++i) {
        const double maximum = std::max(partial.maximum, scores[i]);
        const double old_weight = std::exp(partial.maximum - maximum);
        const double weight = std::exp(scores[i] - maximum);
        partial.denominator = partial.denominator * old_weight + weight;
        partial.numerator = partial.numerator * old_weight + weight * values[i];
        partial.maximum = maximum;
    }
    return partial;
}

double MergeScalar(std::span<const ScalarPartial> partials) {
    double maximum = -std::numeric_limits<double>::infinity();
    for (const auto& partial: partials) {
        maximum = std::max(maximum, partial.maximum);
    }
    double denominator = 0.0;
    double numerator = 0.0;
    for (const auto& partial: partials) {
        if (partial.denominator == 0.0) {
            continue;
        }
        const double weight = std::exp(partial.maximum - maximum);
        denominator += weight * partial.denominator;
        numerator += weight * partial.numerator;
    }
    return numerator / denominator;
}

TEST(CPUFlashDecoding, ScalarReductionIncludesCurrentTokenInShortFinalSplit) {
    std::array<double, 513> scores{}, values{};
    scores.back() = 8.0;
    values.back() = 7.0;
    const auto score = std::span(scores);
    const auto value = std::span(values);
    const double expected = 7.0 / (1.0 + 512.0 * std::exp(-8.0));
    const std::array single{AccumulateScalar(score, value)};
    const std::array two{AccumulateScalar(score.first(256), value.first(256)),
                         AccumulateScalar(score.last(257), value.last(257))};
    const std::array three{two[0], AccumulateScalar(score.subspan(256, 256), value.subspan(256, 256)),
                           AccumulateScalar(score.last(1), value.last(1)), ScalarPartial{}};
    EXPECT_NEAR(MergeScalar(single), expected, 1e-12);
    EXPECT_NEAR(MergeScalar(two), expected, 1e-12);
    EXPECT_NEAR(MergeScalar(three), expected, 1e-12);
}

#if defined(AETHERMIND_TEST_HAS_AVX2_FMA)
class CPUFlashDecodingAvx2 : public ::testing::Test {
protected:
    void SetUp() override {
        ASSERT_TRUE(environment.ok());
        const auto capabilities = cpu::DetectCpuCapabilities();
        ASSERT_TRUE(capabilities.ok());
        if (!capabilities->effective_features.ContainsAll(CpuFeatureSet::From({CpuFeature::kAvx2, CpuFeature::kFma}))) {
            GTEST_SKIP() << "AVX2/FMA is required by the Decode candidates";
        }
    }

private:
    test::ScopedNearestGradualUnderflow environment;
};

struct DecodeInputs {
    static constexpr size_t kQHeads = 9;
    static constexpr size_t kKVHeads = 3;

    explicit DecodeInputs(size_t context, size_t head_dim = 64)
        : dim(head_dim), token_stride(dim + 3), width(dim * kQHeads),
          head_stride((context + 1) * token_stride + 5), keys(kKVHeads * head_stride, kNaN),
          values(keys), query(width + 5) {
        for (size_t h = 0; h < kQHeads; ++h) {
            query[h * dim] = 1.0F;
            query[h * dim + 1] = static_cast<float>(h + 1) / 16.0F;
        }
        for (size_t h = 0; h < kKVHeads; ++h) {
            for (size_t t = 0; t < context; ++t) {
                const size_t offset = h * head_stride + t * token_stride;
                for (size_t d = 0; d < dim; ++d) {
                    keys[offset + d] = static_cast<float>((t + d + h) % 19) / 8.0F;
                    values[offset + d] = static_cast<float>(static_cast<int>((t * 7 + d + h) % 23) - 11) / 8.0F;
                }
                keys[offset] += static_cast<float>(t / 64) * 4.0F;
            }
            const size_t current = h * head_stride + (context - 1) * token_stride;
            keys[current] += 32.0F;
            values[current] = static_cast<float>(h + 1) * 3.0F;
        }
        read.storage = {.key_data = reinterpret_cast<std::byte*>(keys.data()),
                        .value_data = reinterpret_cast<std::byte*>(values.data()),
                        .dtype = DataType::Float32(),
                        .num_kv_heads = kKVHeads,
                        .head_dim = dim,
                        .token_capacity = context + 1,
                        .token_stride_bytes = token_stride * sizeof(float),
                        .head_stride_bytes = head_stride * sizeof(float)};
        read.committed_end = context - 1;
        read.query_begin = context - 1;
        read.query_end = context;
        read.visible_end = context + 1;
    }

    size_t dim, token_stride, width, head_stride;
    std::vector<float> keys, values;
    std::vector<float> query;
    KVCacheReadBinding read{};
};

cpu::detail::AttentionA32KernelArgs MakeDecodeArgs(const DecodeInputs& data, float* output) {
    return {
            .query = data.query.data(),
            .output = output,
            .seq_len = 1,
            .num_q_heads = DecodeInputs::kQHeads,
            .num_kv_heads = DecodeInputs::kKVHeads,
            .head_dim = static_cast<int64_t>(data.dim),
            .query_row_stride = static_cast<int64_t>(data.query.size()),
            .query_col_stride = 1,
            .output_row_stride = static_cast<int64_t>(data.query.size()),
            .output_col_stride = 1,
            .scale = 0.125F};
}

void CompareDecode(DecodeInputs& data, bool expect_flash = true) {
    constexpr float kUnwritten = -999.0F;
    std::vector<float> expected(data.query.size(), kUnwritten), output(expected.size());
    auto args = MakeDecodeArgs(data, expected.data());
    EXPECT_EQ(cpu::detail::UseFlashDecode(args, data.read), expect_flash);
    ASSERT_TRUE(cpu::detail::RunAttentionF32Reference(args, data.read).ok());
    args.output = output.data();
    for (const auto run: {cpu::detail::RunFlashDecode<1>, cpu::detail::RunFlashDecode<>}) {
        std::fill(output.begin(), output.end(), kUnwritten);
        const bool interpose = test::MallocInterposerAvailable();
        if (interpose) {
            test::BeginMallocCallCounting();
        }
        const auto status = run(args, data.read);
        if (interpose) {
            const auto c = test::EndMallocCallCounting();
            EXPECT_EQ(c.malloc_calls + c.calloc_calls + c.realloc_calls + c.free_calls +
                              c.aligned_alloc_calls + c.posix_memalign_calls + c.memalign_calls,
                      0U);
        }
        ASSERT_TRUE(status.ok());
        for (size_t i = 0; i < output.size(); ++i) {
            if (std::isnan(expected[i])) {
                EXPECT_TRUE(std::isnan(output[i])) << i;
            } else if (std::isinf(expected[i]) || i >= data.width) {
                EXPECT_EQ(output[i], expected[i]) << i;
            } else {
                EXPECT_NEAR(output[i], expected[i], kAbsoluteTolerance + kRelativeTolerance * std::abs(expected[i])) << i;
            }
        }
    }
}

TEST_F(CPUFlashDecodingAvx2, MatchesReferenceAcrossBlockAndSplitBoundaries) {
    for (const size_t context: {1, 15, 16, 63, 64, 65, 255, 256, 257, 513, 2048, 2049, 4096}) {
        SCOPED_TRACE(context);
        DecodeInputs data(context);
        CompareDecode(data, context >= 16);
    }
}

TEST_F(CPUFlashDecodingAvx2, SupportsRuntimeHeadDimensionsAcrossSplits) {
    for (size_t dim: {8, 9, 63, 65, 128, 257, 512}) {
        SCOPED_TRACE(dim);
        DecodeInputs data(dim == 512 ? 2048 : 513, dim);
        CompareDecode(data);
    }
}

TEST_F(CPUFlashDecodingAvx2, FallsBackWhenHeadExceedsScratchBudget) {
    DecodeInputs data(513, 513);
    CompareDecode(data, false);
}

TEST_F(CPUFlashDecodingAvx2, PreservesNearZeroResultAfterChangingTheMaximum) {
    constexpr size_t context = 2048;
    DecodeInputs data(context);
    for (size_t token = 0; token < context; ++token) {
        const size_t offset = token * data.token_stride;
        std::fill_n(data.keys.data() + offset, data.dim, 0.0F);
        data.keys[offset] = token < 1024 ? 0.0F : 8.0F;
        data.values[offset] = token < 1024 ? 1.0F : -std::exp(-1.0F);
    }
    CompareDecode(data);
}

TEST_F(CPUFlashDecodingAvx2, SplitReductionRetainsResidualAfterLargeCancellation) {
    constexpr size_t context = 2048;
    DecodeInputs data(context, 65);
    for (size_t token = 0; token < context; ++token) {
        const size_t offset = token * data.token_stride;
        std::fill_n(data.keys.data() + offset, data.dim, 0.0F);
        data.values[offset + data.dim - 1] = token < 512 ? 80.0F : token < 1536 ? 0.001F
                                                                                : -80.0F;
    }
    // Uniform weights leave 1024 small values after the opposite halves cancel.
    constexpr double expected = 1024 * 0.001 / context;
    std::vector<float> output(data.query.size());
    ASSERT_TRUE(cpu::detail::RunFlashDecode<>(MakeDecodeArgs(data, output.data()), data.read).ok());
    for (size_t head = 0; head < DecodeInputs::kQHeads / DecodeInputs::kKVHeads; ++head) {
        EXPECT_NEAR(output[(head + 1) * data.dim - 1], expected, kAbsoluteTolerance);
    }
}

TEST_F(CPUFlashDecodingAvx2, PreservesNearZeroResultWithConcentratedWeights) {
    constexpr size_t context = 2048;
    DecodeInputs data(context);
    for (size_t token = 0; token < context; ++token) {
        const size_t offset = token * data.token_stride;
        std::fill_n(data.keys.data() + offset, data.dim, 0.0F);
        data.keys[offset] = token == 0 || token == context - 1 ? 0.0F : -88.0F;
        data.values[offset] = token == 0 ? 20.0F : token == context - 1 ? -20.0F
                                                                        : 0.00025F;
    }
    CompareDecode(data);
}

TEST_F(CPUFlashDecodingAvx2, NonFiniteScoresPropagateOnlyToAffectedQueryHeads) {
    DecodeInputs data(513);
    data.query[0] = kNaN;
    const size_t last_key_in_second_kv_head = data.head_stride + 512 * data.token_stride;
    data.keys[last_key_in_second_kv_head] = std::numeric_limits<float>::infinity();
    data.query[6 * data.dim] = 2.0F;
    data.keys[2 * data.head_stride] = std::numeric_limits<float>::max();
    CompareDecode(data);
}

TEST_F(CPUFlashDecodingAvx2, NegativeInfinityPrefixPropagatesOnlyToAffectedQueryHeads) {
    DecodeInputs data(513);
    for (size_t token = 0; token < 64; ++token) {
        data.keys[token * data.token_stride] = -std::numeric_limits<float>::infinity();
    }

    std::vector<float> output(data.query.size());
    constexpr size_t group = DecodeInputs::kQHeads / DecodeInputs::kKVHeads;
    for (const auto run: {cpu::detail::RunFlashDecode<1>, cpu::detail::RunFlashDecode<>}) {
        std::fill(output.begin(), output.end(), std::numeric_limits<float>::infinity());
        ASSERT_TRUE(run(MakeDecodeArgs(data, output.data()), data.read).ok());
        for (size_t i = 0; i < data.width; ++i) {
            if (i < group * data.dim) {
                EXPECT_TRUE(std::isnan(output[i])) << i;
            } else {
                EXPECT_TRUE(std::isfinite(output[i])) << i;
            }
        }
    }
}

TEST_F(CPUFlashDecodingAvx2, PropagatesNonFiniteValuesWithZeroAndPositiveWeights) {
    DecodeInputs data(513, 65);
    data.values[2 * data.head_stride + 512 * data.token_stride + data.dim - 1] = std::numeric_limits<float>::infinity();
    const size_t second_head = data.head_stride;
    data.keys[second_head] = -4096.0F;
    data.values[second_head + 2] = std::numeric_limits<float>::infinity();
    CompareDecode(data);
}
#endif

} // namespace
