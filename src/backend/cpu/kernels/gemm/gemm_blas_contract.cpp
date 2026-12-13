#include "gemm_internal.h"

namespace aethermind::cpu::detail {
namespace {

constexpr bool IsKnownLayout(GemmLayout layout) noexcept {
    return layout == GemmLayout::kRowMajor || layout == GemmLayout::kColMajor;
}

constexpr bool IsKnownTranspose(GemmTranspose trans) noexcept {
    return trans == GemmTranspose::kNoTrans || trans == GemmTranspose::kTrans;
}

} // namespace

Status ValidateGemmArgs(const GemmArgs& args) noexcept {
    if (!IsKnownLayout(args.layout)) {
        return Status::InvalidArgument("GEMM received an unknown storage layout");
    }
    if (!IsKnownTranspose(args.trans_a) || !IsKnownTranspose(args.trans_b)) {
        if (args.trans_a == GemmTranspose::kConjTrans ||
            args.trans_b == GemmTranspose::kConjTrans) {
            return Status::Unimplemented("GEMM does not implement conjugate transposition");
        }
        return Status::InvalidArgument("GEMM received an unknown transposition flag");
    }
    if (args.m < 0 || args.n < 0 || args.k < 0) {
        return Status::InvalidArgument("GEMM received a negative extent");
    }
    if (args.alpha != 1.0F || args.beta != 0.0F) {
        return Status::Unimplemented("GEMM implements only alpha == 1 and beta == 0");
    }

    // Lower bounds follow the STORED shape, which `trans` changes: a transposed
    // operand stores [K,M] or [N,K], so its leading axis spans the other extent.
    if (args.lda < MinLda(args.layout, args.trans_a, args.m, args.k) ||
        args.ldb < MinLdb(args.layout, args.trans_b, args.k, args.n) ||
        args.ldc < MinLdc(args.layout, args.m, args.n)) {
        return Status::InvalidArgument(
                "GEMM received a leading dimension below its stored-shape bound");
    }

    if (args.m == 0 || args.n == 0) {
        return Status::Ok();
    }
    if (args.c == nullptr) {
        return Status::InvalidArgument("GEMM requires a non-null output for a nonempty result");
    }
    // A zero K writes zeros without reading either operand.
    if (args.k != 0 && (args.a == nullptr || args.b == nullptr)) {
        return Status::InvalidArgument(
                "GEMM requires non-null operands for a nonempty reduction");
    }
    return Status::Ok();
}

} // namespace aethermind::cpu::detail
