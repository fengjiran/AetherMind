#include "aethermind/backend/cpu/cpu_info.h"
#include "backend/cpu/kernels/attention/attention_a32_kv32_flash_avx2_internal.h"
#include "backend/cpu/kernels/attention/attention_internal.h"
#include "inference/test_malloc_interposer.h"
#include "test_fp_environment_helpers.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <span>
#include <vector>

#include <gtest/gtest.h>

namespace {

using namespace aethermind;

constexpr size_t kHeadDim = 64;
constexpr size_t kBlockKeys = 64;
constexpr float kScale = 0.125F;
constexpr double kAbsoluteTolerance = 1e-5;
constexpr double kRelativeTolerance = 1e-4;
using Head = std::array<float, kHeadDim>;

// Prevalidated contiguous single head mirroring the kernel's online
// arithmetic without replay: non-finite scores and values propagate.
void RunFlashPrefillRow(const Head& query, std::span<const Head> keys,
                        std::span<const Head> values, Head& output) {
    Head numerator{};
    std::array<float, kBlockKeys> scores;
    float maximum = -std::numeric_limits<float>::infinity();
    float denominator = 0.0F;
    for (size_t begin = 0; begin < keys.size(); begin += kBlockKeys) {
        const size_t count = std::min(kBlockKeys, keys.size() - begin);
        float block_max = -std::numeric_limits<float>::infinity();
        for (size_t j = 0; j < count; ++j) {
            float dot = 0.0F;
            for (size_t d = 0; d < kHeadDim; ++d) {
                dot += query[d] * keys[begin + j][d];
            }
            scores[j] = dot * kScale;
            if (scores[j] > block_max) {
                block_max = scores[j];
            }
        }
        if (begin == 0) {
            maximum = block_max;
        } else if (block_max > maximum) {
            const float factor = std::exp(maximum - block_max);
            denominator *= factor;
            for (float& component: numerator) {
                component *= factor;
            }
            maximum = block_max;
        }
        for (size_t j = 0; j < count; ++j) {
            const float weight = std::exp(scores[j] - maximum);
            denominator += weight;
            for (size_t d = 0; d < kHeadDim; ++d) {
                numerator[d] += weight * values[begin + j][d];
            }
        }
    }
    for (size_t d = 0; d < kHeadDim; ++d) {
        output[d] = numerator[d] / denominator;
    }
}

struct RowInputs {
    explicit RowInputs(size_t capacity) : keys(capacity), values(capacity) {
        query[0] = 1.0F;
    }

    Head query{};
    std::vector<Head> keys;
    std::vector<Head> values;

    void Reference(size_t end, Head& output) {
        const cpu::detail::AttentionA32KernelArgs args{
                .query = query.data(),
                .output = output.data(),
                .seq_len = 1,
                .num_q_heads = 1,
                .num_kv_heads = 1,
                .head_dim = kHeadDim,
                .query_row_stride = kHeadDim,
                .query_col_stride = 1,
                .output_row_stride = kHeadDim,
                .output_col_stride = 1,
                .scale = kScale};
        const KVCacheReadBinding read{
                .storage = {.key_data = reinterpret_cast<std::byte*>(keys.data()), .value_data = reinterpret_cast<std::byte*>(values.data()), .dtype = DataType::Float32(), .num_kv_heads = 1, .head_dim = kHeadDim, .token_capacity = keys.size(), .token_stride_bytes = sizeof(Head), .head_stride_bytes = keys.size() * sizeof(Head)},
                .committed_end = end - 1,
                .visible_end = keys.size(),
                .query_begin = end - 1,
                .query_end = end};
        ASSERT_TRUE(cpu::detail::RunAttentionF32Reference(args, read).ok());
    }

    void Compute(size_t end, Head& output) {
        RunFlashPrefillRow(query, std::span(keys).first(end), std::span(values).first(end), output);
    }
};

class CPUAttentionFlashPrefillScalar : public ::testing::Test {
protected:
    void SetUp() override { ASSERT_TRUE(environment.ok()); }

private:
    test::ScopedNearestGradualUnderflow environment;
};

TEST_F(CPUAttentionFlashPrefillScalar, RescalesBothSumsWhenKey65RaisesMaximum) {
    RowInputs row(65);
    for (auto& v: row.values) {
        v.fill(-1.0F);
    }
    row.keys.back()[0] = 32.0F; // score 4
    row.values.back().fill(2.0F);
    Head actual, reference;
    row.Compute(65, actual);
    row.Reference(65, reference);
    const double old_mass = 64.0 * std::exp(-4.0);
    const double expected = (2.0 - old_mass) / (1.0 + old_mass);
    for (size_t d = 0; d < kHeadDim; ++d) {
        EXPECT_NEAR(actual[d], expected, kAbsoluteTolerance);
        EXPECT_NEAR(actual[d], reference[d], kAbsoluteTolerance);
    }
}

TEST_F(CPUAttentionFlashPrefillScalar, FiniteRowsMeetComponentBudgetThrough2048Keys) {
    double max_error = 0.0;
    double max_budget_fraction = 0.0;
    for (unsigned seed: {17U, 83U, 219U}) {
        std::mt19937 random(seed);
        auto sample = [&] { return (static_cast<int>(random() % 2049) - 1024) / 1024.0F; };
        RowInputs row(2048);
        std::generate(row.query.begin() + 1, row.query.end(), sample);
        for (size_t token = 0; token < row.keys.size(); ++token) {
            std::generate(row.keys[token].begin(), row.keys[token].end(), sample);
            std::generate(row.values[token].begin(), row.values[token].end(), sample);
            row.keys[token][0] += static_cast<float>(token / kBlockKeys);
        }
        for (size_t end: {1, 63, 64, 65, 127, 128, 129, 512, 2048}) {
            SCOPED_TRACE(::testing::Message() << "seed=" << seed << " end=" << end);
            Head actual, reference;
            row.Compute(end, actual);
            row.Reference(end, reference);
            for (size_t d = 0; d < kHeadDim; ++d) {
                ASSERT_TRUE(std::isfinite(actual[d]) && std::isfinite(reference[d])) << "dimension=" << d;
                const double error = std::abs(static_cast<double>(actual[d]) - reference[d]);
                const double budget = kAbsoluteTolerance + kRelativeTolerance * std::abs(reference[d]);
                ASSERT_LE(error, budget) << "dimension=" << d;
                max_error = std::max(max_error, error);
                max_budget_fraction = std::max(max_budget_fraction, error / budget);
            }
        }
    }
    RecordProperty("maximum_absolute_error", ::testing::PrintToString(max_error));
    RecordProperty("maximum_budget_fraction", ::testing::PrintToString(max_budget_fraction));
}

TEST_F(CPUAttentionFlashPrefillScalar, NegativeInfinityPrefixPropagatesNaN) {
    RowInputs row(65);
    for (size_t j = 0; j < 64; ++j) {
        row.keys[j][0] = -std::numeric_limits<float>::infinity();
    }
    row.values.back().fill(-3.0F);
    Head output;
    row.Compute(64, output);
    for (float value: output) {
        EXPECT_TRUE(std::isnan(value));
    }
    // exp(-Inf - -Inf) is NaN, so the finite key in the second block cannot
    // recover the row under mainstream propagation semantics.
    row.Compute(65, output);
    for (float value: output) {
        EXPECT_TRUE(std::isnan(value));
    }
}

TEST_F(CPUAttentionFlashPrefillScalar, RescaleFactorCanBeSubnormalOrRoundToZero) {
    RowInputs row(65);
    for (size_t j = 0; j < 64; ++j) {
        row.values[j].fill(1.0F);
    }
    Head output, reference;
    row.keys.back()[0] = 96.0F / kScale;
    row.Compute(65, output);
    row.Reference(65, reference);
    EXPECT_EQ(std::fpclassify(output[0]), FP_SUBNORMAL);
    EXPECT_EQ(output, reference);
    row.keys.back()[0] = 128.0F / kScale;
    row.Compute(65, output);
    EXPECT_EQ(output, Head{});
}

TEST_F(CPUAttentionFlashPrefillScalar, ExceptionalScoresPropagateNaN) {
    RowInputs row(65);
    row.query[0] = 2.0F;
    for (float key: {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN(),
                     std::numeric_limits<float>::max()}) {
        row.keys.back()[0] = key;
        Head output;
        row.Compute(65, output);
        for (float value: output) {
            EXPECT_TRUE(std::isnan(value));
        }
    }
}

TEST_F(CPUAttentionFlashPrefillScalar, OnlyTheSecondRowSeesTheDiagonalNaN) {
    RowInputs row(65);
    row.values.back()[3] = std::numeric_limits<float>::quiet_NaN();
    Head output;
    row.Compute(64, output);
    EXPECT_EQ(output, Head{});
    row.Compute(65, output);
    for (size_t d = 0; d < kHeadDim; ++d) {
        if (d == 3) {
            EXPECT_TRUE(std::isnan(output[d]));
        } else {
            EXPECT_EQ(output[d], 0.0F);
        }
    }
}

TEST_F(CPUAttentionFlashPrefillScalar, GlobalWeightDeterminesInfiniteValueClassification) {
    RowInputs row(65);
    row.values[0][0] = -std::numeric_limits<float>::infinity();
    row.values[0][1] = std::numeric_limits<float>::infinity();
    Head output;
    row.Compute(65, output);
    EXPECT_EQ(output[0], -std::numeric_limits<float>::infinity());
    EXPECT_EQ(output[1], std::numeric_limits<float>::infinity());
    row.keys.back()[0] = 1024.0F; // exp(-128) rounds to zero in FP32.
    row.Compute(65, output);
    EXPECT_TRUE(std::isnan(output[0]));
    EXPECT_TRUE(std::isnan(output[1]));
    EXPECT_EQ(output[2], 0.0F);
}

TEST_F(CPUAttentionFlashPrefillScalar, WeightedValueOverflowPropagatesThroughRescale) {
    RowInputs row(65);
    row.values[0][0] = row.values[1][0] = std::numeric_limits<float>::max();
    Head output;
    row.Compute(64, output);
    EXPECT_EQ(output[0], std::numeric_limits<float>::infinity());
    row.keys.back()[0] = 1024.0F;
    row.Compute(65, output);
    // The rescale multiplies the overflowed numerator by zero: Inf * 0 is NaN.
    EXPECT_TRUE(std::isnan(output[0]));
    for (size_t d = 1; d < kHeadDim; ++d) {
        EXPECT_EQ(output[d], 0.0F);
    }
}

#if defined(AETHERMIND_TEST_HAS_AVX2_FMA)
class CPUAttentionFlashPrefillAvx2 : public ::testing::Test {
protected:
    void SetUp() override {
        ASSERT_TRUE(environment.ok());
        const auto capabilities = cpu::DetectCpuCapabilities();
        ASSERT_TRUE(capabilities.ok());
        if (!capabilities->effective_features.ContainsAll(CpuFeatureSet::From({CpuFeature::kAvx2, CpuFeature::kFma}))) {
            GTEST_SKIP() << "AVX2/FMA is required by the Prefill candidate";
        }
    }

private:
    test::ScopedNearestGradualUnderflow environment;
};

// Compare each SIMD row to the scalar prototype (same online semantics: the
// frozen budget for finite components, classification for non-finite ones)
// and, for finite components, to the independent reference. NaN payloads are
// unspecified.
void CheckFlashPrefillPair(RowInputs& data, const std::array<Head, 2>& queries, size_t end0,
                           bool require_distinct_flash_result = false) {
    std::array<float, 2 * kHeadDim> flat_queries, output{};
    std::copy(queries[0].begin(), queries[0].end(), flat_queries.begin());
    std::copy(queries[1].begin(), queries[1].end(), flat_queries.begin() + kHeadDim);
    const cpu::detail::AttentionA32KernelArgs args{
            .query = flat_queries.data(),
            .output = output.data(),
            .seq_len = 2,
            .num_q_heads = 1,
            .num_kv_heads = 1,
            .head_dim = kHeadDim,
            .query_row_stride = kHeadDim,
            .query_col_stride = 1,
            .output_row_stride = kHeadDim,
            .output_col_stride = 1,
            .scale = kScale};
    const KVCacheReadBinding read{
            .storage = {.key_data = reinterpret_cast<std::byte*>(data.keys.data()), .value_data = reinterpret_cast<std::byte*>(data.values.data()), .dtype = DataType::Float32(), .num_kv_heads = 1, .head_dim = kHeadDim, .token_capacity = data.keys.size(), .token_stride_bytes = sizeof(Head), .head_stride_bytes = data.keys.size() * sizeof(Head)},
            .committed_end = end0 - 1,
            .visible_end = data.keys.size(),
            .query_begin = end0 - 1,
            .query_end = end0 + 1};
    ASSERT_TRUE(cpu::detail::RunFlashAttentionF32Avx2(args, read).ok());
    bool distinct = false;
    for (size_t i = 0; i < 2; ++i) {
        data.query = queries[i];
        Head scalar{}, reference{};
        data.Compute(end0 + i, scalar);
        data.Reference(end0 + i, reference);
        for (size_t d = 0; d < kHeadDim; ++d) {
            const float actual = output[i * kHeadDim + d];
            if (std::isnan(scalar[d])) {
                ASSERT_TRUE(std::isnan(actual)) << "row " << i << " dimension " << d;
            } else if (!std::isfinite(scalar[d])) {
                ASSERT_EQ(actual, scalar[d]) << "row " << i << " dimension " << d;
            } else {
                ASSERT_NEAR(actual, scalar[d], kAbsoluteTolerance + kRelativeTolerance * std::abs(scalar[d])) << "row " << i << " dimension " << d;
                if (std::isfinite(reference[d])) {
                    ASSERT_NEAR(actual, reference[d], kAbsoluteTolerance + kRelativeTolerance * std::abs(reference[d]));
                    distinct |= actual != reference[d];
                }
            }
        }
    }
    if (require_distinct_flash_result) {
        EXPECT_TRUE(distinct) << "The healthy row must distinguish FlashAttention from two-pass rounding";
    }
}

TEST_F(CPUAttentionFlashPrefillAvx2, DispatchRescalesWhenLaterBlockRaisesMaximum) {
    constexpr size_t rows = 32;
    RowInputs data(kBlockKeys + rows);
    for (size_t token = 0; token < kBlockKeys; ++token) {
        data.values[token][0] = 1.0F;
    }
    data.keys[kBlockKeys][0] = 6.0F / kScale;

    Head expected{}, two_pass{};
    data.Compute(kBlockKeys + 1, expected);
    data.Reference(kBlockKeys + 1, two_pass);
    ASSERT_NE(expected[0], two_pass[0]);

    constexpr float padding = -99.0F;
    const size_t capacity = data.keys.size();
    for (int64_t dims: {8, 9, 63, 64, 65, 128, 257}) {
        SCOPED_TRACE(dims);
        const auto head_dim = static_cast<size_t>(dims);
        const size_t output_stride = head_dim + 1;
        std::vector<float> query(rows * head_dim), output(rows * output_stride, padding);
        std::vector<float> keys(capacity * head_dim), values(keys.size());
        for (size_t row = 0; row < rows; ++row) {
            query[(row + 1) * head_dim - 1] = 1.0F;
        }
        keys[(kBlockKeys + 1) * head_dim - 1] = data.keys[kBlockKeys][0];
        std::fill_n(values.begin(), kBlockKeys * head_dim, 1.0F);
        const cpu::detail::AttentionA32KernelArgs args{
                .query = query.data(),
                .output = output.data(),
                .seq_len = rows,
                .num_q_heads = 1,
                .num_kv_heads = 1,
                .head_dim = dims,
                .query_row_stride = static_cast<int64_t>(head_dim),
                .query_col_stride = 1,
                .output_row_stride = static_cast<int64_t>(output_stride),
                .output_col_stride = 1,
                .scale = kScale};
        const KVCacheReadBinding read{
                .storage = {.key_data = reinterpret_cast<std::byte*>(keys.data()),
                            .value_data = reinterpret_cast<std::byte*>(values.data()),
                            .dtype = DataType::Float32(),
                            .num_kv_heads = 1,
                            .head_dim = head_dim,
                            .token_capacity = capacity,
                            .token_stride_bytes = head_dim * sizeof(float),
                            .head_stride_bytes = capacity * head_dim * sizeof(float)},
                .committed_end = kBlockKeys,
                .visible_end = capacity,
                .query_begin = kBlockKeys,
                .query_end = capacity};
        ASSERT_TRUE(cpu::detail::RunAttentionF32Avx2(args, read).ok());
        for (size_t d = 0; d < head_dim; ++d) {
            EXPECT_EQ(output[d], expected[0]) << d;
        }
        for (size_t row = 0; row < rows; ++row) {
            EXPECT_EQ(output[row * output_stride + head_dim], padding) << row;
        }
    }
}
TEST_F(CPUAttentionFlashPrefillAvx2, ScalarTailNaNPropagatesOnlyInVisibleRow) {
    constexpr size_t dim = 9;
    constexpr size_t capacity = kBlockKeys + 2;
    std::array<float, 2 * dim> query{}, output{}, reference{};
    std::array<float, capacity * dim> keys{}, values{};
    query[dim - 1] = query.back() = 1.0F;
    for (size_t token = 0; token < kBlockKeys; ++token) {
        values[token * dim] = 1.0F;
    }
    keys[(kBlockKeys + 1) * dim - 1] = keys.back() = 6.0F / kScale;
    values.back() = std::numeric_limits<float>::quiet_NaN();
    cpu::detail::AttentionA32KernelArgs args{
            .query = query.data(),
            .output = reference.data(),
            .seq_len = 2,
            .num_q_heads = 1,
            .num_kv_heads = 1,
            .head_dim = dim,
            .query_row_stride = dim,
            .query_col_stride = 1,
            .output_row_stride = dim,
            .output_col_stride = 1,
            .scale = kScale};
    const KVCacheReadBinding read{
            .storage = {.key_data = reinterpret_cast<std::byte*>(keys.data()),
                        .value_data = reinterpret_cast<std::byte*>(values.data()),
                        .dtype = DataType::Float32(),
                        .num_kv_heads = 1,
                        .head_dim = dim,
                        .token_capacity = capacity,
                        .token_stride_bytes = dim * sizeof(float),
                        .head_stride_bytes = keys.size() * sizeof(float)},
            .committed_end = kBlockKeys,
            .visible_end = capacity,
            .query_begin = kBlockKeys,
            .query_end = capacity};
    ASSERT_TRUE(cpu::detail::RunAttentionF32Reference(args, read).ok());
    args.output = output.data();
    ASSERT_TRUE(cpu::detail::RunFlashAttentionF32Avx2(args, read).ok());
    EXPECT_NE(output[0], reference[0]);
    EXPECT_NEAR(output[0], reference[0], kAbsoluteTolerance + kRelativeTolerance * std::abs(reference[0]));
    EXPECT_EQ(output[dim - 1], 0.0F);
    EXPECT_NEAR(output[dim], reference[dim], kAbsoluteTolerance + kRelativeTolerance * std::abs(reference[dim]));
    EXPECT_TRUE(std::isnan(output.back()));
}

TEST_F(CPUAttentionFlashPrefillAvx2, FusesValueAccumulationInVectorLanesAndScalarTail) {
    constexpr size_t rows = 8, dim = 9, capacity = kBlockKeys - 1 + rows;
    std::array<float, rows * dim> query{}, output{};
    std::array<float, capacity * dim> keys{}, values{};
    for (size_t row = 0; row < rows; ++row) {
        query[row * dim] = 1.0F;
    }
    keys[dim] = -1.0F / kScale;

    constexpr float value = 1.25F;
    const float weight = std::exp(-1.0F);
    const float rounded_product = weight * value;
    std::fill_n(values.begin(), dim, -rounded_product);
    std::fill_n(values.begin() + dim, dim, value);
    // Separate rounding cancels exactly. FMA retains the product's residual.
    const double residual = static_cast<double>(weight) * value - rounded_product;
    EXPECT_NE(residual, 0.0);

    const cpu::detail::AttentionA32KernelArgs args{
            .query = query.data(),
            .output = output.data(),
            .seq_len = rows,
            .num_q_heads = 1,
            .num_kv_heads = 1,
            .head_dim = dim,
            .query_row_stride = dim,
            .query_col_stride = 1,
            .output_row_stride = dim,
            .output_col_stride = 1,
            .scale = kScale};
    // The first block takes the causal path at position 1 and the grouped
    // path at position 63.
    for (size_t query_begin: {size_t{1}, kBlockKeys - 1}) {
        SCOPED_TRACE(query_begin);
        const KVCacheReadBinding read{
                .storage = {.key_data = reinterpret_cast<std::byte*>(keys.data()), .value_data = reinterpret_cast<std::byte*>(values.data()), .dtype = DataType::Float32(), .num_kv_heads = 1, .head_dim = dim, .token_capacity = capacity, .token_stride_bytes = dim * sizeof(float), .head_stride_bytes = capacity * dim * sizeof(float)},
                .committed_end = query_begin,
                .visible_end = query_begin + rows,
                .query_begin = query_begin,
                .query_end = query_begin + rows};
        ASSERT_TRUE(cpu::detail::RunFlashAttentionF32Avx2(args, read).ok());
        for (size_t row = 0; row < rows; ++row) {
            const double expected = residual / (static_cast<double>(query_begin + row) + weight);
            const double tolerance = kRelativeTolerance * std::abs(expected);
            for (size_t d = 0; d < dim; ++d) {
                EXPECT_NEAR(output[row * dim + d], expected, tolerance) << "row=" << row << " dimension=" << d;
            }
        }
    }
}

TEST_F(CPUAttentionFlashPrefillAvx2, MatchesScalarAcrossCausalBlockBoundaries) {
    RowInputs data(2048);
    std::mt19937 random(219);
    auto sample = [&] { return (static_cast<int>(random() % 2049) - 1024) / 1024.0F; };
    std::array<Head, 2> queries;
    for (auto& q: queries) {
        std::generate(q.begin(), q.end(), sample);
        q[0] = 1.0F;
    }
    for (size_t j = 0; j < data.keys.size(); ++j) {
        std::generate(data.keys[j].begin(), data.keys[j].end(), sample);
        std::generate(data.values[j].begin(), data.values[j].end(), sample);
        data.keys[j][0] += static_cast<float>(j / kBlockKeys);
    }
    for (size_t end0: {1, 62, 63, 64, 65, 127, 128, 511, 2047}) {
        SCOPED_TRACE(end0);
        CheckFlashPrefillPair(data, queries, end0, end0 == 2047);
    }
    queries[0][0] = std::numeric_limits<float>::quiet_NaN();
    CheckFlashPrefillPair(data, queries, 2047, true);
}

TEST_F(CPUAttentionFlashPrefillAvx2, DiagonalPoisonAndRescaleAffectOnlyVisibleRow) {
    for (size_t end0: {63, 64, 65}) {
        SCOPED_TRACE(end0);
        RowInputs data(end0 + 1);
        std::array<Head, 2> queries{data.query, data.query};
        data.keys.back()[0] = 96.0F / kScale;
        for (auto& v: data.values) {
            v.fill(1.0F);
        }
        data.values.back().fill(0.0F);
        CheckFlashPrefillPair(data, queries, end0);
        data.values.back()[13] = std::numeric_limits<float>::quiet_NaN();
        CheckFlashPrefillPair(data, queries, end0);
        data.values[0][0] = std::numeric_limits<float>::infinity();
        data.keys.back()[0] = 128.0F / kScale;
        CheckFlashPrefillPair(data, queries, end0);
    }
}

TEST_F(CPUAttentionFlashPrefillAvx2, NegativeInfinityPrefixPropagatesNaN) {
    RowInputs data(65);
    std::array<Head, 2> queries{data.query, data.query};
    for (size_t j = 0; j < 64; ++j) {
        data.keys[j][0] = -std::numeric_limits<float>::infinity();
    }
    data.values.back().fill(-3.0F);
    CheckFlashPrefillPair(data, queries, 64);
    queries[1][0] = 2.0F;
    data.keys.back()[0] = std::numeric_limits<float>::max();
    CheckFlashPrefillPair(data, queries, 64);
}

TEST_F(CPUAttentionFlashPrefillAvx2, OddTailAndGroupedHeadsHonorPaddedBindings) {
    constexpr size_t rows = 3, q_heads = 6, kv_heads = 2, width = q_heads * kHeadDim;
    constexpr size_t capacity = 68, token_stride = kHeadDim + 3, head_stride = capacity * token_stride + 5;
    constexpr size_t q_stride = width + 1, out_stride = width + 5;
    std::vector<float> q(rows * q_stride), output(rows * out_stride, -99.0F), reference = output;
    std::vector<float> keys(kv_heads * head_stride, std::numeric_limits<float>::quiet_NaN()), values = keys;
    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = static_cast<float>(i % 17) / 16.0F;
    }
    for (size_t h = 0; h < kv_heads; ++h) {
        for (size_t j = 0; j < capacity - 1; ++j) {
            for (size_t d = 0; d < kHeadDim; ++d) {
                const size_t offset = h * head_stride + j * token_stride + d;
                keys[offset] = static_cast<float>((j + d + h) % 19) / 16.0F;
                values[offset] = static_cast<float>((j * d + h) % 23) / 16.0F;
            }
        }
    }
    cpu::detail::AttentionA32KernelArgs args{.query = q.data(), .output = reference.data(), .seq_len = rows, .num_q_heads = q_heads, .num_kv_heads = kv_heads, .head_dim = kHeadDim, .query_row_stride = q_stride, .query_col_stride = 1, .output_row_stride = out_stride, .output_col_stride = 1, .scale = kScale};
    const KVCacheReadBinding read{.storage = {.key_data = reinterpret_cast<std::byte*>(keys.data()), .value_data = reinterpret_cast<std::byte*>(values.data()), .dtype = DataType::Float32(), .num_kv_heads = kv_heads, .head_dim = kHeadDim, .token_capacity = capacity, .token_stride_bytes = token_stride * sizeof(float), .head_stride_bytes = head_stride * sizeof(float)},
                                  .committed_end = 64,
                                  .visible_end = capacity,
                                  .query_begin = 64,
                                  .query_end = 67};
    ASSERT_TRUE(cpu::detail::RunAttentionF32Reference(args, read).ok());
    args.output = output.data();
    const bool count = test::MallocInterposerAvailable();
    if (count) test::BeginMallocCallCounting();
    const auto status = cpu::detail::RunFlashAttentionF32Avx2(args, read);
    if (count) {
        const auto c = test::EndMallocCallCounting();
        EXPECT_EQ(c.malloc_calls + c.calloc_calls + c.realloc_calls + c.free_calls + c.aligned_alloc_calls + c.posix_memalign_calls + c.memalign_calls, 0U);
    }
    ASSERT_TRUE(status.ok());
    for (size_t i = 0; i < output.size(); ++i) {
        if (i % out_stride >= width) {
            EXPECT_EQ(output[i], reference[i]);
        } else {
            EXPECT_NEAR(output[i], reference[i], kAbsoluteTolerance + kRelativeTolerance * std::abs(reference[i]));
        }
    }
}

TEST_F(CPUAttentionFlashPrefillAvx2, TileRowBoundariesMatchReferenceWithScalarTail) {
    constexpr size_t head_dim = 65, capacity = 96;
    for (size_t rows: {8, 9, 16, 17}) {
        for (size_t query_begin: {40, 70}) {
            SCOPED_TRACE(rows);
            SCOPED_TRACE(query_begin);
            const size_t q_stride = head_dim + 1, out_stride = head_dim + 3;
            std::vector<float> q(rows * q_stride), output(rows * out_stride, -99.0F), reference = output;
            std::vector<float> keys(capacity * head_dim), values(keys.size());
            for (size_t i = 0; i < q.size(); ++i) {
                q[i] = static_cast<float>(i % 17) / 16.0F;
            }
            for (size_t j = 0; j < capacity; ++j) {
                for (size_t d = 0; d < head_dim; ++d) {
                    keys[j * head_dim + d] = static_cast<float>((j + d) % 19) / 16.0F;
                    values[j * head_dim + d] = static_cast<float>((j * d) % 23) / 16.0F;
                }
            }
            cpu::detail::AttentionA32KernelArgs args{.query = q.data(), .output = reference.data(), .seq_len = static_cast<int64_t>(rows), .num_q_heads = 1, .num_kv_heads = 1, .head_dim = head_dim, .query_row_stride = static_cast<int64_t>(q_stride), .query_col_stride = 1, .output_row_stride = static_cast<int64_t>(out_stride), .output_col_stride = 1, .scale = kScale};
            const KVCacheReadBinding read{
                    .storage = {.key_data = reinterpret_cast<std::byte*>(keys.data()), .value_data = reinterpret_cast<std::byte*>(values.data()), .dtype = DataType::Float32(), .num_kv_heads = 1, .head_dim = head_dim, .token_capacity = capacity, .token_stride_bytes = head_dim * sizeof(float), .head_stride_bytes = capacity * head_dim * sizeof(float)},
                    .committed_end = static_cast<int64_t>(query_begin),
                    .visible_end = capacity,
                    .query_begin = static_cast<int64_t>(query_begin),
                    .query_end = static_cast<int64_t>(query_begin + rows)};
            ASSERT_TRUE(cpu::detail::RunAttentionF32Reference(args, read).ok());
            args.output = output.data();
            const bool count = test::MallocInterposerAvailable();
            if (count) test::BeginMallocCallCounting();
            const auto status = cpu::detail::RunFlashAttentionF32Avx2(args, read);
            if (count) {
                const auto calls = test::EndMallocCallCounting();
                EXPECT_EQ(calls.malloc_calls + calls.calloc_calls + calls.realloc_calls + calls.free_calls + calls.aligned_alloc_calls + calls.posix_memalign_calls + calls.memalign_calls, 0U);
            }
            ASSERT_TRUE(status.ok());
            for (size_t i = 0; i < output.size(); ++i) {
                if (i % out_stride >= head_dim) {
                    EXPECT_EQ(output[i], reference[i]) << i;
                } else if (std::isnan(reference[i])) {
                    EXPECT_TRUE(std::isnan(output[i])) << i;
                } else if (std::isfinite(reference[i])) {
                    EXPECT_NEAR(output[i], reference[i], kAbsoluteTolerance + kRelativeTolerance * std::abs(reference[i])) << i;
                } else {
                    EXPECT_EQ(output[i], reference[i]) << i;
                }
            }
        }
    }
}

TEST_F(CPUAttentionFlashPrefillAvx2, GqaTilesMatchReferenceAcrossBlockBoundaries) {
    constexpr size_t rows = 17, q_heads = 9, kv_heads = 3, capacity = 96;
    constexpr size_t width = q_heads * kHeadDim, token_stride = kHeadDim + 1, head_stride = capacity * token_stride + 5;
    constexpr size_t q_stride = width + 2, out_stride = width + 3;
    std::vector<float> q(rows * q_stride), output(rows * out_stride, -99.0F), reference = output;
    std::vector<float> keys(kv_heads * head_stride, std::numeric_limits<float>::quiet_NaN()), values = keys;
    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = static_cast<float>(i % 17) / 16.0F;
    }
    for (size_t h = 0; h < kv_heads; ++h) {
        for (size_t j = 0; j < capacity; ++j) {
            for (size_t d = 0; d < kHeadDim; ++d) {
                const size_t offset = h * head_stride + j * token_stride + d;
                keys[offset] = static_cast<float>((j + d + h) % 19) / 16.0F;
                values[offset] = static_cast<float>((j * d + h) % 23) / 16.0F;
            }
        }
    }
    for (size_t query_begin: {40, 62}) {
        SCOPED_TRACE(query_begin);
        cpu::detail::AttentionA32KernelArgs args{.query = q.data(), .output = reference.data(), .seq_len = static_cast<int64_t>(rows), .num_q_heads = q_heads, .num_kv_heads = kv_heads, .head_dim = kHeadDim, .query_row_stride = static_cast<int64_t>(q_stride), .query_col_stride = 1, .output_row_stride = static_cast<int64_t>(out_stride), .output_col_stride = 1, .scale = kScale};
        const KVCacheReadBinding read{.storage = {.key_data = reinterpret_cast<std::byte*>(keys.data()), .value_data = reinterpret_cast<std::byte*>(values.data()), .dtype = DataType::Float32(), .num_kv_heads = kv_heads, .head_dim = kHeadDim, .token_capacity = capacity, .token_stride_bytes = token_stride * sizeof(float), .head_stride_bytes = head_stride * sizeof(float)},
                                      .committed_end = static_cast<int64_t>(query_begin),
                                      .visible_end = capacity,
                                      .query_begin = static_cast<int64_t>(query_begin),
                                      .query_end = static_cast<int64_t>(query_begin + rows)};
        ASSERT_TRUE(cpu::detail::RunAttentionF32Reference(args, read).ok());
        args.output = output.data();
        const bool count = test::MallocInterposerAvailable();
        if (count) test::BeginMallocCallCounting();
        const auto status = cpu::detail::RunFlashAttentionF32Avx2(args, read);
        if (count) {
            const auto calls = test::EndMallocCallCounting();
            EXPECT_EQ(calls.malloc_calls + calls.calloc_calls + calls.realloc_calls + calls.free_calls + calls.aligned_alloc_calls + calls.posix_memalign_calls + calls.memalign_calls, 0U);
        }
        ASSERT_TRUE(status.ok());
        for (size_t i = 0; i < output.size(); ++i) {
            if (i % out_stride >= width) {
                EXPECT_EQ(output[i], reference[i]) << i;
            } else if (std::isnan(reference[i])) {
                EXPECT_TRUE(std::isnan(output[i])) << i;
            } else if (std::isfinite(reference[i])) {
                EXPECT_NEAR(output[i], reference[i], kAbsoluteTolerance + kRelativeTolerance * std::abs(reference[i])) << i;
            } else {
                EXPECT_EQ(output[i], reference[i]) << i;
            }
        }
    }
}

void CheckCachedPair(RowInputs& data, const std::array<Head, 2>& queries, size_t end0) {
    std::array<float, 2 * kHeadDim> flat_queries, output{}, expected{};
    std::copy(queries[0].begin(), queries[0].end(), flat_queries.begin());
    std::copy(queries[1].begin(), queries[1].end(), flat_queries.begin() + kHeadDim);
    cpu::detail::AttentionA32KernelArgs args{
            .query = flat_queries.data(),
            .output = output.data(),
            .seq_len = 2,
            .num_q_heads = 1,
            .num_kv_heads = 1,
            .head_dim = kHeadDim,
            .query_row_stride = kHeadDim,
            .query_col_stride = 1,
            .output_row_stride = kHeadDim,
            .output_col_stride = 1,
            .scale = kScale};
    const KVCacheReadBinding read{
            .storage = {.key_data = reinterpret_cast<std::byte*>(data.keys.data()), .value_data = reinterpret_cast<std::byte*>(data.values.data()), .dtype = DataType::Float32(), .num_kv_heads = 1, .head_dim = kHeadDim, .token_capacity = data.keys.size(), .token_stride_bytes = sizeof(Head), .head_stride_bytes = data.keys.size() * sizeof(Head)},
            .committed_end = end0 - 1,
            .visible_end = data.keys.size(),
            .query_begin = end0 - 1,
            .query_end = end0 + 1};
    ASSERT_TRUE(cpu::detail::RunAttentionF32CachedPrefillAvx2(args, read).ok());
    args.output = expected.data();
    ASSERT_TRUE(cpu::detail::RunAttentionF32TwoPassAvx2(args, read).ok());
    for (size_t i = 0; i < output.size(); ++i) {
        if (std::isnan(expected[i])) {
            ASSERT_TRUE(std::isnan(output[i])) << "component=" << i;
        } else {
            ASSERT_EQ(output[i], expected[i]) << "component=" << i;
        }
    }
}

TEST_F(CPUAttentionFlashPrefillAvx2, CachedScoresMatchTwoPassAcrossBoundariesAndMaximumGrowth) {
    RowInputs data(2048);
    std::mt19937 random(219);
    auto sample = [&] { return (static_cast<int>(random() % 2049) - 1024) / 1024.0F; };
    std::array<Head, 2> queries;
    for (auto& query: queries) {
        std::generate(query.begin(), query.end(), sample);
        query[0] = 1.0F;
    }
    for (size_t token = 0; token < data.keys.size(); ++token) {
        std::generate(data.keys[token].begin(), data.keys[token].end(), sample);
        std::generate(data.values[token].begin(), data.values[token].end(), sample);
        data.keys[token][0] += static_cast<float>(token / kBlockKeys);
    }
    for (size_t end0: {1, 62, 63, 64, 65, 127, 128, 511, 2047}) {
        SCOPED_TRACE(end0);
        CheckCachedPair(data, queries, end0);
    }
}

TEST_F(CPUAttentionFlashPrefillAvx2, CachedScoresPreserveExceptionalClassifications) {
    for (size_t end0: {63, 64, 65, 2047}) {
        SCOPED_TRACE(end0);
        RowInputs data(end0 + 1);
        const std::array<Head, 2> queries{data.query, data.query};
        for (float key: {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN(),
                         std::numeric_limits<float>::max()}) {
            data.keys.back()[0] = key;
            CheckCachedPair(data, queries, end0);
        }
        data.keys.back()[0] = 0.0F;
        data.values.back()[13] = std::numeric_limits<float>::quiet_NaN();
        CheckCachedPair(data, queries, end0);
        data.values.back()[13] = std::numeric_limits<float>::infinity();
        CheckCachedPair(data, queries, end0);
        std::fill(data.keys.begin(), data.keys.end(), Head{});
        for (auto& key: data.keys) {
            key[0] = -std::numeric_limits<float>::infinity();
        }
        CheckCachedPair(data, queries, end0);
    }
}

TEST_F(CPUAttentionFlashPrefillAvx2, CachedScoresFallBackBeyondFixedCapacity) {
    RowInputs data(2049);
    const std::array<Head, 2> queries{data.query, data.query};
    CheckCachedPair(data, queries, 2047);
    CheckCachedPair(data, queries, 2048);
}

TEST_F(CPUAttentionFlashPrefillAvx2, CachedScoresHonorOddTailPaddedGroupsWithoutAllocation) {
    constexpr size_t rows = 3, q_heads = 6, kv_heads = 2, width = q_heads * kHeadDim;
    constexpr size_t capacity = 68, token_stride = kHeadDim + 3, head_stride = capacity * token_stride + 5;
    constexpr size_t q_stride = width + 1, out_stride = width + 5;
    std::vector<float> q(rows * q_stride), output(rows * out_stride, -99.0F), expected = output;
    std::vector<float> keys(kv_heads * head_stride, std::numeric_limits<float>::quiet_NaN()), values = keys;
    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = static_cast<float>(i % 17) / 16.0F;
    }
    for (size_t h = 0; h < kv_heads; ++h) {
        for (size_t token = 0; token < capacity - 1; ++token) {
            for (size_t d = 0; d < kHeadDim; ++d) {
                const size_t offset = h * head_stride + token * token_stride + d;
                keys[offset] = static_cast<float>((token + d + h) % 19) / 16.0F;
                values[offset] = static_cast<float>((token * d + h) % 23) / 16.0F;
            }
        }
    }
    cpu::detail::AttentionA32KernelArgs args{.query = q.data(), .output = output.data(), .seq_len = rows, .num_q_heads = q_heads, .num_kv_heads = kv_heads, .head_dim = kHeadDim, .query_row_stride = q_stride, .query_col_stride = 1, .output_row_stride = out_stride, .output_col_stride = 1, .scale = kScale};
    const KVCacheReadBinding read{.storage = {.key_data = reinterpret_cast<std::byte*>(keys.data()), .value_data = reinterpret_cast<std::byte*>(values.data()), .dtype = DataType::Float32(), .num_kv_heads = kv_heads, .head_dim = kHeadDim, .token_capacity = capacity, .token_stride_bytes = token_stride * sizeof(float), .head_stride_bytes = head_stride * sizeof(float)},
                                  .committed_end = 64,
                                  .visible_end = capacity,
                                  .query_begin = 64,
                                  .query_end = 67};
    ASSERT_TRUE(cpu::detail::RunAttentionF32Reference(args, read).ok());
    args.output = expected.data();
    ASSERT_TRUE(cpu::detail::RunAttentionF32TwoPassAvx2(args, read).ok());
    args.output = output.data();
    const bool count = test::MallocInterposerAvailable();
    if (count) test::BeginMallocCallCounting();
    const auto status = cpu::detail::RunAttentionF32CachedPrefillAvx2(args, read);
    if (count) {
        const auto calls = test::EndMallocCallCounting();
        EXPECT_EQ(calls.malloc_calls + calls.calloc_calls + calls.realloc_calls + calls.free_calls + calls.aligned_alloc_calls + calls.posix_memalign_calls + calls.memalign_calls, 0U);
    }
    ASSERT_TRUE(status.ok());
    for (size_t i = 0; i < output.size(); ++i) {
        EXPECT_EQ(output[i], expected[i]) << "index=" << i;
    }
}
#endif

} // namespace
