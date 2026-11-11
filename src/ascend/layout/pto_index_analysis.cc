/*!
 * \file pto_index_analysis.cc
 * \brief Low-level read-only index/address analysis shared by PTO lane-layout
 * planning and the PTO Verify/Vectorize consumers (see pto_index_analysis.h).
 */

#include "pto_index_analysis.h"

#include "ascend/transform/parallel_to_pto_utils.h"

#include <tvm/ir/op.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>

#include <algorithm>
#include <functional>
#include <limits>
#include <sstream>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tvm {
namespace tl {
namespace pto {

using namespace tirx;
using ffi::GetRef;
using ffi::Map;
using ffi::ObjectRef;

namespace {

// Substitute `from` -> `to` inside an expression tree.
class VarSubstituter : public ExprMutator {
public:
  VarSubstituter(const VarNode *from, PrimExpr to)
      : from_(from), to_(std::move(to)) {}

private:
  PrimExpr VisitExpr_(const VarNode *op) final {
    if (op == from_) {
      return to_;
    }
    return ffi::GetRef<PrimExpr>(op);
  }
  const VarNode *from_;
  PrimExpr to_;
};

} // namespace

PrimExpr SubstituteVar(const PrimExpr &expr, const VarNode *from, PrimExpr to) {
  return VarSubstituter(from, std::move(to))(expr);
}

std::pair<int64_t, int64_t> CheckedPtoPadding(int64_t extent, int64_t lanes) {
  // The PTO lane loop indexes with int32, so any extent above the int32
  // range can never execute; rejecting it here (before the padding
  // addition) also makes an int64 overflow of extent + pad impossible:
  // with extent <= INT32_MAX and lanes <= 256, extent + pad stays far
  // below INT64_MAX.
  constexpr int64_t kMaxIndex = std::numeric_limits<int32_t>::max();
  if (extent > kMaxIndex) {
    std::ostringstream oss;
    oss << "PTO extent " << extent << " exceeds the int32 index space (max "
        << kMaxIndex << ")";
    throw PtoAnalysisError(oss.str());
  }
  const int64_t pad = extent % lanes == 0 ? 0 : lanes - extent % lanes;
  const int64_t padded = extent + pad;
  // Classified re-check: an extent within int32 still gets a distinct
  // diagnostic when the padded value itself crosses the boundary.
  if (padded > kMaxIndex) {
    std::ostringstream oss;
    oss << "PTO padded extent " << padded
        << " exceeds the int32 index space (max " << kMaxIndex << ")";
    throw PtoAnalysisError(oss.str());
  }
  return {pad, padded};
}

Optional<PrimExpr> ResolveIndexAliases(const PrimExpr &index,
                                       const Map<Var, PrimExpr> &bind_env) {
  if (bind_env.empty()) {
    return index;
  }
  // Load-dependent Bind definitions are values, including arithmetic aliases
  // of a saved load. Keep their identity instead of creating fresh UB reads.
  using VarSet =
      std::unordered_set<Var, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>;
  Map<Var, Integer> load_dependency;
  VarSet inspecting;
  constexpr int kMaxDepth = 64;
  std::function<bool(const PrimExpr &, int)> depends_on_load =
      [&](const PrimExpr &expr, int depth) {
        if (depth > kMaxDepth) {
          return false; // The ordinary alias budget diagnoses this chain.
        }
        bool result = false;
        PostOrderVisit(expr, [&](const ObjectRef &node) {
          if (node.as<BufferLoadNode>()) {
            result = true;
          } else if (const auto *vn = node.as<VarNode>()) {
            Var var = GetRef<Var>(vn);
            if (load_dependency.count(var)) {
              result |= load_dependency[var]->value != 0;
            } else if (bind_env.count(var) && !inspecting.count(var)) {
              inspecting.insert(var);
              bool dependency = depends_on_load(bind_env[var], depth + 1);
              load_dependency.Set(var, Integer(dependency ? 1 : 0));
              result |= dependency;
              inspecting.erase(var);
            }
          }
        });
        return result;
      };
  // Expression-size budget. The depth cap alone is not enough —
  // every substitution round can double the expression (x1 = i + i;
  // x2 = x1 + x1; ...), so a 26-deep chain already exploded to 2^26 nodes
  // and died minutes later on a raw tvm int32-literal assertion instead of
  // a diagnostic. Count the nodes after each round and reject once the
  // budget is exceeded. Legal chains (plain var aliases, (i + x) - x
  // style cancellations) stay far below the budget and resolve quickly.
  constexpr int64_t kMaxNodes = 4096;
  auto count_nodes = [](const PrimExpr &expr) {
    int64_t nodes = 0;
    PostOrderVisit(expr, [&](const ObjectRef &) { ++nodes; });
    return nodes;
  };
  PrimExpr result = index;
  try {
    for (int depth = 0; depth <= kMaxDepth; ++depth) {
      Optional<Var> alias;
      PostOrderVisit(result, [&](const ObjectRef &node) {
        if (auto var = node.as<Var>(); !alias && var && bind_env.count(*var) &&
                                       !depends_on_load(bind_env[*var], 0)) {
          alias = var.value();
        }
      });
      if (!alias) {
        return result;
      }
      result =
          SubstituteVar(result, alias.value().get(), bind_env[alias.value()]);
      if (count_nodes(result) > kMaxNodes) {
        std::ostringstream oss;
        oss << "bind alias resolution exceeded the expression-size budget ("
            << kMaxNodes
            << " nodes); the alias chain expands too much "
               "(e.g. doubling definitions like x = y + y)";
        throw PtoAnalysisError(oss.str());
      }
    }
  } catch (const ffi::Error &err) {
    // A tvm-internal failure during substitution (e.g. an int32
    // literal overflowing while an expression is rebuilt) must surface as
    // an analysis diagnostic, not a raw Check failed crash.
    throw PtoAnalysisError(
        std::string("bind alias resolution hit a tvm-internal error: ") +
        err.what());
  }
  return std::nullopt;
}

Array<PrimExpr> PtoAddressMetadata(const Buffer &buffer,
                                   const Array<PrimExpr> &indices) {
  Array<PrimExpr> metadata;
  if (!is_zero(buffer->elem_offset))
    metadata.push_back(buffer->elem_offset);
  bool uses_outer_coordinate = false;
  for (size_t axis = 0; axis < indices.size(); ++axis) {
    if (buffer->strides.empty()) {
      if (uses_outer_coordinate) {
        metadata.push_back(buffer->shape[axis]);
      }
      uses_outer_coordinate |= !is_zero(indices[axis]);
    } else if (!is_zero(indices[axis])) {
      metadata.push_back(buffer->strides[axis]);
    }
  }
  return metadata;
}

bool IsOrdinaryUbScope(const std::string &scope) {
  return scope == "shared" || scope == "shared.dyn";
}

bool IsPtoIndexDType(DataType dtype) {
  return (dtype.is_int() || dtype.is_uint()) && dtype.lanes() == 1 &&
         (dtype.bits() == 8 || dtype.bits() == 16 || dtype.bits() == 32);
}

// Find register operands that cannot be remapped as scalar coordinates.
// Binds already have their final representation at the definition site.
static ValueKind IndexOperandKind(const PrimExpr &expr,
                                  const ValueContext &ctx) {
  ValueKind kind = ValueKind::kScalar;
  // Full-width local accesses are tracked by private_indices. Captured
  // Bind values in vmi_registers must still be one-lane registers.
  auto check_register = [&](const Var &var) {
    auto width = ctx.mapping.vmi_registers.Get(var);
    if (!width)
      return;
    if (*width != 1)
      throw PtoAnalysisError(
          "address requires a scalar, got a lane-private value: " +
          std::string(var->name_hint) + " (full-width VMI register)");
    kind = std::max(kind, ValueKind::kOneLaneVmi);
  };
  std::vector<PrimExpr> pending{expr};
  std::unordered_set<Var, ffi::ObjectPtrHash, ffi::ObjectPtrEqual> seen;
  while (!pending.empty()) {
    PrimExpr current = pending.back();
    pending.pop_back();
    PreOrderVisit(current, [&](const ObjectRef &node) {
      if (auto var = node.as<Var>()) {
        if (!seen.insert(*var).second)
          return false;
        check_register(*var);
        if (auto rhs = ctx.bind_env.Get(*var)) {
          if (auto info = ctx.Lookup(*var)) {
            if (info->IsScalar())
              return false;
            kind = std::max(kind, info->kind);
          }
          // Also check for captured registers hidden behind an alias.
          if (!ctx.mapping.vmi_registers.empty())
            pending.push_back(*rhs);
        }
      } else if (const auto *load = node.as<BufferLoadNode>()) {
        check_register(load->buffer->data);
        for (const auto &field :
             PtoAddressMetadata(load->buffer, load->indices))
          pending.push_back(field);
      } else if (auto part = node.as<PrimExpr>()) {
        if (kind != ValueKind::kVectorVmi && RequiresPointValue(*part))
          kind = std::max(kind, InferValueKind(*part, ctx));
      }
      return true;
    });
  }
  return kind;
}

bool NeedsVmiIndexValue(const PrimExpr &expr, const ValueContext &ctx) {
  return IndexOperandKind(expr, ctx) != ValueKind::kScalar;
}

bool IsPtoScalarCoordinate(const PrimExpr &expr, const Var &vector_var,
                           const Map<Var, PrimExpr> &bind_env,
                           const PtoInverseMapping &mapping) {
  bool scalar = IsPtoIndexDType(expr.dtype());
  PostOrderVisit(expr, [&](const ObjectRef &node) {
    // A Select can consume a one-lane comparison even without a load.
    auto value = node.as<PrimExpr>();
    if (node.as<BufferLoadNode>() || node.as<CallNode>() ||
        node.as<CastNode>() || (value && RequiresPointValue(*value))) {
      scalar = false;
    } else if (const auto *op = node.as<VarNode>()) {
      Var var = GetRef<Var>(op);
      scalar &= var.dtype().lanes() == 1 && !var.same_as(vector_var) &&
                !var.same_as(mapping.lane_var) &&
                !mapping.vmi_registers.count(var) && !bind_env.count(var);
    }
  });
  return scalar;
}

// A local load can be an intermediate operand in an integer offset.
// Cast planning checks conversions, and the unit verifier checks the slot.
static bool IsIndexLoadScope(const Buffer &buffer) {
  const auto &scope = buffer.scope();
  return IsOrdinaryUbScope(scope) ||
         ((scope == "local" || scope == "local.var") &&
          IsSupportedScalarDType(buffer->dtype));
}

bool IsSupportedScalarCall(const CallNode *op) {
  if (op->op.same_as(builtin::if_then_else())) {
    // Leave both arms in the original lazy expression, including a division
    // guarded by a scalar parameter. Layout still proves the access pattern.
    return op->args.size() == 3 && op->args[0].dtype() == DataType::Bool() &&
           op->dtype.is_scalar() &&
           (op->dtype.is_int() || op->dtype.is_uint()) &&
           op->args[1].dtype() == op->dtype && op->args[2].dtype() == op->dtype;
  }
  return op->op.same_as(builtin::reinterpret()) ||
         op->op.same_as(builtin::bitwise_and()) ||
         op->op.same_as(builtin::bitwise_or()) ||
         op->op.same_as(builtin::bitwise_xor()) ||
         op->op.same_as(builtin::bitwise_not()) ||
         op->op.same_as(builtin::shift_left()) ||
         op->op.same_as(builtin::shift_right());
}

static bool CheckAddressExpr(const PrimExpr &expr,
                             const PtoInverseMapping *mapping) {
  // Existing coordinate arithmetic remains legal. Ordinary UB loads are
  // classified with their lane dependence separately; calls with no index
  // lowering and memory in other address spaces remain unsupported.
  class AddressCheck : public ExprVisitor {
  public:
    explicit AddressCheck(const PtoInverseMapping *mapping)
        : mapping_(mapping) {}
    bool supported = true;
    void VisitExpr_(const CallNode *op) final {
      if (!supported) {
        return;
      }
      const auto *op_node = op->op.as<OpNode>();
      std::string name = op_node != nullptr ? op_node->name : "call";
      // Pure index intrinsics with defined semantics may appear; only
      // known-pure builtins are currently allowed.
      // call_extern/call_pure_extern/call_llvm_intrin etc. are rejected:
      // their effect is opaque to this pass.
      if (name == "tir.tvm_access_ptr" || name == "tl.access_ptr" ||
          name == "tir.address_of" || IsSupportedScalarCall(op) ||
          CheckPtoValueCall(GetRef<Call>(op))) {
        ExprVisitor::VisitExpr_(op);
        return;
      }
      supported = false;
    }
    void VisitExpr_(const BufferLoadNode *op) final {
      if (!IsIndexLoadScope(op->buffer) &&
          !(mapping_ && mapping_->vmi_registers.count(op->buffer->data))) {
        supported = false;
        return;
      }
      ExprVisitor::VisitExpr_(op);
    }
    void VisitExprDefault_(const ffi::Object *) final { /* fine */ }

  private:
    const PtoInverseMapping *mapping_;
  };
  AddressCheck checker(mapping);
  checker(expr);
  return checker.supported;
}

bool IsSupportedAddressExpr(const PrimExpr &expr) {
  return CheckAddressExpr(expr, nullptr);
}

bool IsSupportedAddressExpr(const PrimExpr &expr,
                            const PtoInverseMapping &mapping) {
  return CheckAddressExpr(expr, &mapping);
}

namespace {

// This expression is used only for lane-dependence proofs. Replacing a loaded
// value by a symbolic scalar (uniform) or symbolic coefficient times lane
// (varying) avoids proving a varying saved load to be a uniform scalar base.
// All occurrences of one Bind reuse its symbol; separate source loads do not.
class LoadedValueProof : public ExprMutator {
public:
  explicit LoadedValueProof(const ValueContext &ctx)
      : loop_var_(ctx.loop_var), mapping_(ctx.mapping),
        bind_env_(ctx.bind_env) {
    mapping_.BindDomain(&analyzer_);
    for (const For &loop : mapping_.serial_loops)
      analyzer_.Bind(loop->loop_var,
                     Range::FromMinExtent(loop->min, loop->extent));
  }

  // Compare each expression with the same saved values at lane zero.
  bool IsUniform(const PrimExpr &expr) {
    PrimExpr value = VisitExpr(expr);
    return analyzer_.CanProveEqual(value, AtLaneZero(value));
  }

  AccessPattern Classify(const PrimExpr &offset) {
    PrimExpr value = VisitExpr(offset);
    PrimExpr start = AtLaneZero(value);
    if (analyzer_.CanProveEqual(value, start + mapping_.lane_var)) {
      return AccessPattern::kContinuous;
    }
    return analyzer_.CanProveEqual(value, start) ? AccessPattern::kLaneUniform
                                                 : AccessPattern::kIndexed;
  }

private:
  PrimExpr VisitExpr_(const VarNode *op) final {
    Var var = GetRef<Var>(op);
    if (var.same_as(loop_var_)) {
      return mapping_.index_expr;
    }
    if (!bind_env_.count(var)) {
      return var;
    }
    if (symbols_.count(var)) {
      return symbols_[var];
    }
    if (visiting_.count(var) || visiting_.size() >= 64) {
      throw PtoAnalysisError("cyclic or too deep loaded index Bind definition");
    }
    visiting_.insert(var);
    auto resolved = ResolveIndexAliases(var, bind_env_);
    if (!resolved) {
      throw PtoAnalysisError("too deep loaded index Bind definition");
    }
    PrimExpr result = resolved.value().same_as(var)
                          ? MakeSymbol(var.dtype(), IsUniform(bind_env_[var]))
                          : VisitExpr(*resolved);
    visiting_.erase(var);
    // Preserve the entire definition's identity, even for an arithmetic alias
    // of a saved index; it is evaluated where the Bind appears in the source.
    symbols_.Set(var, result);
    return result;
  }

  PrimExpr VisitExpr_(const BufferLoadNode *op) final {
    if (mapping_.private_indices.count(op->buffer->data.get()))
      return MakeSymbol(op->dtype, false);
    bool uniform = true;
    for (const PrimExpr &offset : op->buffer->ElemOffset(op->indices)) {
      uniform &= IsUniform(offset);
    }
    return MakeSymbol(op->dtype, uniform);
  }

  PrimExpr AtLaneZero(const PrimExpr &value) const {
    return SubstituteVar(value, mapping_.lane_var.get(),
                         make_zero(mapping_.lane_var.dtype()));
  }

  PrimExpr MakeSymbol(DataType dtype, bool uniform) {
    // A saved mask is a predicate, not an integer offset. Model a varying
    // predicate by comparing an opaque per-lane value against zero.
    if (dtype == DataType::Bool())
      return MakeSymbol(DataType::Int(32), uniform) != 0;
    const bool supported = uniform ? IsSupportedScalarDType(dtype)
                                   : IsSupportedElementDType(dtype);
    if (!supported) {
      throw PtoAnalysisError("unsupported dtype in a loaded index expression");
    }
    Var symbol("pto_loaded_index", dtype);
    if (uniform) {
      return symbol;
    }
    // Give the intercept an independent symbol too: the saved value at lane
    // zero is not zero. Otherwise a product could incorrectly lose a varying
    // dependence just because the proof substituted lane=0.
    Var slope("pto_loaded_index_stride", dtype);
    PrimExpr typed_lane = Cast(dtype, mapping_.lane_var);
    return symbol + slope * typed_lane;
  }

  const Var &loop_var_;
  const PtoInverseMapping &mapping_;
  const Map<Var, PrimExpr> &bind_env_;
  arith::Analyzer analyzer_;
  Map<Var, PrimExpr> symbols_;
  std::unordered_set<Var, ffi::ObjectPtrHash, ffi::ObjectPtrEqual> visiting_;
};

// Indexed addresses are emitted through the ordinary expression converter.
// Keep its integer arithmetic subset here instead of accepting every pure
// coordinate node merely because continuous scalar addressing can handle it.
class IndexedExprCheck : public ExprFunctor<bool(const PrimExpr &)> {
public:
  IndexedExprCheck(const ValueContext &ctx, LoadedValueProof &proof)
      : ctx_(ctx), mapping_(ctx.mapping), bind_env_(ctx.bind_env),
        proof_(proof) {}

  void Check(const PrimExpr &expr) {
    // A complete scalar coordinate is remapped directly. A vector offset
    // must also pass the same computation checks as its eventual emission.
    if (RequiresVmi(expr))
      AnalyzeValue(expr, ctx_);
  }

private:
  // Validate the expression and return whether conversion emits a VMI value.
  // Algebraic uniformity alone does not turn an operation on VMI operands
  // into a scalar operation.
  bool RequiresVmi(const PrimExpr &expr) {
    if (IsPtoScalarCoordinate(expr, ctx_.loop_var, bind_env_, mapping_)) {
      return false;
    }
    return VisitExpr(expr);
  }

  // A nested load through a saved vector mask still produces a vector.
  // Its consumer must use the vector cast and narrowing rules.
  bool RequiresFullWidth(const PrimExpr &value) {
    return !proof_.IsUniform(value) ||
           IndexOperandKind(value, ctx_) == ValueKind::kVectorVmi;
  }

  bool VisitExpr_(const VarNode *op) final {
    Var var = GetRef<Var>(op);
    if (bind_env_.count(var)) {
      if (auto cached = bind_requires_vmi_.Get(var)) {
        return *cached;
      }
      if (visiting_.count(var) || visiting_.size() >= 64) {
        throw PtoAnalysisError("cyclic or too deep loaded index definition");
      }
      visiting_.insert(var);
      bool requires_vmi = RequiresVmi(bind_env_[var]);
      visiting_.erase(var);
      bind_requires_vmi_.Set(var, requires_vmi);
      return requires_vmi;
    }
    return var.same_as(ctx_.loop_var) || var.same_as(mapping_.lane_var) ||
           mapping_.vmi_registers.count(var);
  }

  bool VisitExpr_(const BufferLoadNode *op) final {
    if (mapping_.vmi_registers.count(op->buffer->data)) {
      // IndexOperandKind already checked that this register has one lane.
      return true;
    }
    if (!IsIndexLoadScope(op->buffer)) {
      throw PtoAnalysisError(
          "gather/scatter indices must be loaded from "
          "ordinary UB or local slots; Fragment and GM are unsupported");
    }
    // This load's address is classified separately. Its coordinates are not
    // values emitted by ConvertExpr (for example, a buffer-version index).
    return RequiresFullWidth(GetRef<BufferLoad>(op));
  }

  bool VisitExpr_(const CastNode *op) final {
    // A boolean-to-integer cast selects 1 or 0. Its predicate is a compute
    // value, just like the condition of an explicit Select.
    if (op->value.dtype().is_bool() && IsPtoIndexDType(op->dtype)) {
      return !AnalyzeValue(GetRef<PrimExpr>(op), ctx_).result.IsScalar();
    }
    const bool point = IsPtoFloatToIndex(GetRef<PrimExpr>(op)) &&
                       !RequiresFullWidth(op->value);
    const bool requires_vmi = point || RequiresVmi(op->value);
    CastContext context{requires_vmi ? CastValueKind::kVectorVmi
                                     : CastValueKind::kScalar,
                        requires_vmi && !point ? mapping_.lanes : 1};
    std::string why;
    if (!PlanValueCast(op, context, &why)) {
      throw PtoAnalysisError(
          "indexed offset Cast has no supported conversion: " + why);
    }
    return requires_vmi;
  }

  bool VisitExpr_(const CallNode *op) final {
    Call call = GetRef<Call>(op);
    if (op->op.same_as(builtin::if_then_else()) && IsSupportedScalarCall(op)) {
      // Keep the guarded computation inside the lazy scalar expression.
      if (!AnalyzeValue(call, ctx_).result.IsScalar()) {
        throw PtoAnalysisError(
            "indexed if_then_else requires a scalar condition and arms");
      }
      return false;
    }
    if (!CheckPtoValueCall(call)) {
      return VisitExprDefault_(op);
    }
    bool requires_vmi = false;
    for (const PrimExpr &arg : call->args) {
      requires_vmi |= RequiresVmi(arg);
    }
    return requires_vmi;
  }

  bool VisitExpr_(const FloatImmNode *) final { return false; }

  bool OperandsRequireVmi(const PrimExpr &lhs, const PrimExpr &rhs) {
    // Validate both operands even when the first one already needs VMI.
    bool requires_vmi = RequiresVmi(lhs);
    requires_vmi |= RequiresVmi(rhs);
    return requires_vmi;
  }

  bool BinaryRequiresVmi(const char *vmi_op, DataType dtype,
                         const PrimExpr &lhs, const PrimExpr &rhs) {
    const bool requires_vmi = OperandsRequireVmi(lhs, rhs);
    if (requires_vmi && !IsSupportedVectorBinaryOp(vmi_op, dtype)) {
      std::ostringstream oss;
      oss << vmi_op << " on " << dtype
          << " elements is not supported by the VMI operation matrix";
      throw PtoAnalysisError(oss.str());
    }
    return requires_vmi;
  }

  bool VisitExpr_(const AddNode *op) final {
    return BinaryRequiresVmi("vadd", op->dtype, op->a, op->b);
  }
  bool VisitExpr_(const SubNode *op) final {
    return BinaryRequiresVmi("vsub", op->dtype, op->a, op->b);
  }
  bool VisitExpr_(const MulNode *op) final {
    return BinaryRequiresVmi("vmul", op->dtype, op->a, op->b);
  }
  bool VisitExpr_(const DivNode *op) final {
    return BinaryRequiresVmi("vdiv", op->dtype, op->a, op->b);
  }
  bool VisitExpr_(const FloorDivNode *op) final {
    return BinaryRequiresVmi("vfloordiv", op->dtype, op->a, op->b);
  }
  bool VisitExpr_(const FloorModNode *op) final {
    return BinaryRequiresVmi("vfloormod", op->dtype, op->a, op->b);
  }

  bool VisitExpr_(const ModNode *op) final {
    return OperandsRequireVmi(op->a, op->b);
  }
  bool VisitExpr_(const MinNode *op) final {
    return OperandsRequireVmi(op->a, op->b);
  }
  bool VisitExpr_(const MaxNode *op) final {
    return OperandsRequireVmi(op->a, op->b);
  }
  bool VisitExpr_(const SelectNode *op) final {
    // The condition is a compute value, checked by AnalyzeValue. Only the
    // arms contribute integer offsets.
    if (!IsPtoIndexDType(op->dtype))
      throw PtoAnalysisError(
          "indexed Select requires an 8-, 16- or 32-bit integer result");
    RequiresVmi(op->true_value);
    RequiresVmi(op->false_value);
    return !AnalyzeValue(GetRef<PrimExpr>(op), ctx_).result.IsScalar();
  }
  bool VisitExprDefault_(const ffi::Object *op) final {
    throw PtoAnalysisError(std::string("unsupported indexed offset node ") +
                           op->GetTypeKey());
  }

  const ValueContext &ctx_;
  const PtoInverseMapping &mapping_;
  const Map<Var, PrimExpr> &bind_env_;
  LoadedValueProof &proof_;
  Map<Var, bool> bind_requires_vmi_;
  std::unordered_set<Var, ffi::ObjectPtrHash, ffi::ObjectPtrEqual> visiting_;
};

} // namespace

bool IsPtoLaneUniform(const PrimExpr &expr, const ValueContext &ctx) {
  return LoadedValueProof(ctx).IsUniform(expr);
}

void CheckPtoIndexedOffsetExpr(const PrimExpr &offset,
                               const ValueContext &ctx) {
  LoadedValueProof proof(ctx);
  IndexedExprCheck checker(ctx, proof);
  checker.Check(offset);
}

MemoryAccess AnalyzePtoAddress(const Buffer &buffer,
                               const ffi::Array<PrimExpr> &indices,
                               const ValueContext &ctx,
                               const PtoStoreContext *store) {
  const auto &mapping = ctx.mapping;
  const auto &vector_var = ctx.loop_var;
  const auto &bind_env = ctx.bind_env;
  MemoryAccess result;
  result.buffer = buffer;
  result.is_write = store != nullptr;

  ffi::Array<PrimExpr> resolved;
  for (const PrimExpr &index : indices) {
    Optional<PrimExpr> alias = ResolveIndexAliases(index, bind_env);
    if (!alias.defined()) {
      throw PtoAnalysisError("index Bind alias chain is too deep or cyclic");
    }
    if (!IsSupportedAddressExpr(alias.value(), mapping)) {
      throw PtoAnalysisError("address expression contains an unsupported "
                             "call or index load");
    }
    resolved.push_back(alias.value());
    PrimExpr inverse =
        SubstituteVar(alias.value(), vector_var.get(), mapping.index_expr);
    result.indices_after_inverse.push_back(inverse);
    result.start_indices.push_back(SubstituteVar(
        inverse, mapping.lane_var.get(), make_zero(mapping.lane_var.dtype())));
  }
  ffi::Array<PrimExpr> offsets = buffer->ElemOffset(resolved);
  if (offsets.size() != 1) {
    throw PtoAnalysisError("ElemOffset must return exactly one physical axis");
  }
  result.source_indices = resolved;
  result.original_offset = offsets[0];

  const ValueKind index_kind = IndexOperandKind(result.original_offset, ctx);
  result.logical_pattern =
      LoadedValueProof(ctx).Classify(result.original_offset);
  using Instruction = MemoryAccess::Instruction;
  if (index_kind == ValueKind::kVectorVmi ||
      result.logical_pattern == AccessPattern::kIndexed) {
    result.instruction = Instruction::kIndexed;
  } else if (store && !store->can_use_point_store) {
    // Only lane zero can write in Parallel(1). A masked vstore then works
    // for both continuous and uniform addresses at a block boundary.
    if (mapping.logical_extent == 1 && index_kind == ValueKind::kScalar) {
      if (PtoContinuousStoreAlignmentError(result, ctx, *store)) {
        result.instruction = Instruction::kSingleLaneScatter;
      }
    } else if (result.logical_pattern == AccessPattern::kLaneUniform) {
      result.instruction = Instruction::kIndexed;
    }
  }
  if (result.RequiresIndexedInstruction()) {
    result.CheckIndexedDType();
  } else if (index_kind != ValueKind::kScalar) {
    throw PtoAnalysisError(
        std::string(store ? "store" : "load") +
        " address requires a scalar base, got OneLaneVmi. Store the VMI "
        "result in UB and reload it as a scalar of the same type");
  }
  return result;
}

std::string MemoryAccess::CheckVectorAccessDType() const {
  // A uniform address can still require a gather with a vector index operand.
  if (!is_write && logical_pattern == AccessPattern::kLaneUniform &&
      !RequiresIndexedInstruction())
    return {};
  if (!buffer->dtype.is_bool() && IsSupportedElementDType(buffer->dtype))
    return {};
  std::ostringstream reason;
  reason << "element dtype " << buffer->dtype << " is not supported for vector "
         << (is_write ? "stores" : "loads");
  return reason.str();
}

DataType MemoryAccess::IndexedPayloadDType() const {
  // PTOAS lowers byte scatter for integers. Preserve the FP8 bit pattern
  // by using the same byte view for the register and the destination.
  if (instruction == Instruction::kSingleLaneScatter &&
      buffer->dtype.is_scalar() && IsSupportedFloat8(buffer->dtype))
    return DataType::UInt(8);
  return buffer->dtype;
}

void MemoryAccess::CheckIndexedDType() const {
  const DataType dtype = IndexedPayloadDType();
  const bool byte_integer =
      dtype.bits() == 8 && (dtype.is_int() || dtype.is_uint());
  if (dtype.lanes() != 1 ||
      (!byte_integer && dtype.bits() != 16 && dtype.bits() != 32) ||
      !(dtype.is_int() || dtype.is_uint() || dtype.is_float() ||
        dtype.is_bfloat16())) {
    throw PtoAnalysisError(
        "indexed gather/scatter requires an int8/uint8, B16 or B32 payload");
  }
}

} // namespace pto
} // namespace tl
} // namespace tvm
