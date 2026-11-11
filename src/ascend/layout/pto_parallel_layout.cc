/*!
 * \file pto_parallel_layout.cc
 * \brief PTO lane-layout construction for T.Parallel units.
 */

#include "pto_parallel_layout.h"

#include <tvm/arith/analyzer.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>

#include <algorithm>
#include <bitset>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../transform/parallel_to_pto_utils.h"
#include "pto_index_analysis.h"

namespace tvm {
namespace tl {
namespace pto {

using namespace tirx;
using ffi::Array;
using ffi::Map;

namespace {

// Track the Parallel units whose per-lane values can reach each local slot
// or region-level Bind. A slot's register width alone says nothing about
// whether a read observes a previous iteration or a private temporary.
class LaneDependencyAnalysis : public StmtVisitor {
  using UnitSet = PtoLayoutValues::UnitSet;
  // SIMD_VF supports up to 256 lanes. Each writer reaches the lanes that
  // have not been overwritten by a later unit.
  using Lanes = std::bitset<256>;
  using Writers =
      std::unordered_map<For, Lanes, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>;
  using Definitions =
      std::unordered_map<Var, Writers, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>;

public:
  LaneDependencyAnalysis(const Map<Var, int64_t> &locals, int64_t lanes,
                         arith::Analyzer *analyzer, UnitSet *dependent)
      : locals_(locals), lanes_(lanes), analyzer_(analyzer),
        dependent_(dependent) {}

private:
  static bool MergeWriters(Writers &into, const Writers &from, Lanes mask) {
    bool changed = false;
    for (const auto &[writer, lanes] : from) {
      Lanes incoming = lanes & mask;
      if (incoming.none())
        continue;
      auto &prior = into[writer];
      changed |= (incoming & ~prior).any();
      prior |= incoming;
    }
    return changed;
  }

  static bool Merge(Definitions &into, const Definitions &from,
                    Lanes mask = ~Lanes{}) {
    bool changed = false;
    for (const auto &[var, writers] : from)
      changed |= MergeWriters(into[var], writers, mask);
    return changed;
  }

  Writers Sources(const PrimExpr &expr) const {
    Writers writers;
    if (definitions_.empty())
      return writers;
    PostOrderVisit(expr, [&](const ObjectRef &node) {
      const auto *load = node.as<BufferLoadNode>();
      // A view can read a slot through its origin or stride. Follow those
      // operands at the access site, including views of nested index loads.
      if (load) {
        for (const auto &field :
             PtoAddressMetadata(load->buffer, load->indices))
          MergeWriters(writers, Sources(field), active_);
      }
      auto var = load ? Optional<Var>(load->buffer->data) : node.as<Var>();
      if (var) {
        auto it = definitions_.find(*var);
        if (it != definitions_.end())
          MergeWriters(writers, it->second, active_);
      }
    });
    return writers;
  }

  void VisitExpr(const PrimExpr &expr) final {
    auto writers = Sources(expr);
    if (!writers.empty()) {
      for (const auto &writer : writers)
        dependent_->insert(writer.first);
      if (unit_.defined())
        dependent_->insert(unit_);
    }
  }

  void VisitStmt_(const BindNode *op) final {
    // A snapshot between units keeps its writers even if the slot is reset.
    if (unit_.defined())
      VisitExpr(op->value);
    else
      definitions_[op->var] = Sources(op->value);
  }

  void VisitStmt_(const BufferStoreNode *op) final {
    const Var &data = op->buffer->data;
    for (const auto &field : PtoAddressMetadata(op->buffer, op->indices))
      VisitExpr(field);
    if (!unit_.defined() && locals_.Get(data) == lanes_) {
      definitions_[data] = Sources(op->value);
      return;
    }
    // Evaluate the RHS before killing the incoming value (acc = acc + x).
    StmtVisitor::VisitStmt_(op);
    if (unit_.defined() && locals_.Get(data) == lanes_)
      definitions_.erase(data);
  }

  void VisitStmt_(const IfThenElseNode *op) final {
    VisitExpr(op->condition);
    auto other = definitions_;
    VisitStmt(op->then_case);
    definitions_.swap(other);
    if (op->else_case)
      VisitStmt(*op->else_case);
    // An incoming value is dead only if both arms overwrite it.
    Merge(definitions_, other);
  }

  void VisitStmt_(const ForNode *op) final {
    if (op->kind == ForKind::kParallel) {
      VisitUnit(GetRef<For>(op));
      return;
    }
    const int64_t *extent = as_const_int(op->extent);
    if (extent && *extent == 0)
      return;
    // Prove entry before assuming the loop variable is in range. Only
    // nested loops may use those bounds to prove their own trip counts.
    const bool may_skip = !extent && !analyzer_->CanProve(op->extent > 0);
    ScopedPtoLoopBounds bounds(analyzer_, GetRef<For>(op));
    auto entry = definitions_;
    VisitStmt(op->body);
    // Inside a unit, stores only kill incoming values. Between units a
    // serial back edge can carry definitions to earlier reads.
    if (!unit_.defined()) {
      for (int64_t i = 1; !extent || i < *extent; ++i) {
        if (!Merge(entry, definitions_))
          break;
        definitions_ = entry;
        VisitStmt(op->body);
      }
    }
    if (may_skip)
      Merge(definitions_, entry);
  }

  void VisitUnit(const For &root) {
    const auto *inner = root->body.as<ForNode>();
    const bool two_dim = inner && inner->kind == ForKind::kParallel;
    const Stmt &body = two_dim ? inner->body : root->body;
    // Either axis may be selected. A read can see the union of their
    // active prefixes, but a store only guarantees the intersection.
    auto prefix = [&](const PrimExpr &extent) {
      const int64_t *n = as_const_int(extent);
      const int64_t width = n && *n > 0 ? std::min(*n, lanes_) : lanes_;
      return ~Lanes{} >> (Lanes{}.size() - width);
    };
    Lanes outer_lanes = prefix(root->extent);
    Lanes inner_lanes = two_dim ? prefix(inner->extent) : outer_lanes;
    active_ = outer_lanes | inner_lanes;
    auto entry = definitions_;
    unit_ = root;
    // Seed potential loop-carried values. A definite store in this
    // iteration removes the seed before subsequent reads of the slot.
    std::unordered_set<Var, ffi::ObjectPtrHash, ffi::ObjectPtrEqual> writes;
    PostOrderVisit(body, [&](const ObjectRef &node) {
      if (const auto *store = node.as<BufferStoreNode>()) {
        const Var &data = store->buffer->data;
        if (locals_.Get(data) == lanes_) {
          writes.insert(data);
          definitions_[data][root] = active_;
        }
      }
    });
    VisitStmt(body);
    unit_ = {};
    Merge(definitions_, entry, ~(outer_lanes & inner_lanes));
    for (const Var &data : writes)
      definitions_[data][root] = active_;
    active_ = ~Lanes{};
  }

  const Map<Var, int64_t> &locals_;
  int64_t lanes_;
  arith::Analyzer *analyzer_;
  UnitSet *dependent_;
  Definitions definitions_;
  For unit_;
  Lanes active_ = ~Lanes{};
};

// Collect the T.Parallel loop variables in the same traversal order used by
// the generic parallel operator: outermost first, descending through the whole
// body (including serial loops between parallel layers).
class PtoParallelLoopCollector : public tirx::StmtExprVisitor {
public:
  Array<IterVar> loop_vars;

  void VisitStmt_(const ForNode *op) final {
    if (op->kind == ForKind::kParallel) {
      loop_vars.push_back(IterVar(Range(op->min, op->extent), op->loop_var,
                                  IterVarType::kDataPar));
    }
    tirx::StmtExprVisitor::VisitStmt_(op);
  }
};

// Pick the vectorized dimension of a two-layer Parallel nest from the buffer
// accesses. Both dimensions use the same address classification as the
// consumers. Preserve existing lane ownership for units with per-lane state.
// Otherwise minimize total iterations (kept extent * ceil(selected extent /
// lanes)), then per-iteration gather + scatter count, then scatter count.
// Count source accesses without predicting CSE or physical instruction costs.
// The proof domain includes the padded tail lanes.
class PtoAccessCollector : public tirx::StmtExprVisitor {
public:
  PtoAccessCollector(const ParallelStorageQuery &storage,
                     arith::Analyzer *analyzer)
      : storage_(storage), scope_(analyzer->Clone()) {}
  struct Access {
    Buffer buffer;
    Array<PrimExpr> indices;
    bool is_write;
    bool conditional;
    /*! The definition environment at this access's program point
     * (binds in scope, mirrors the consumers' lexical rules). */
    Map<Var, PrimExpr> bind_env;
    Array<For> serial_loops;
    std::shared_ptr<arith::Analyzer> scope;
    PrimExpr store_value{};
    Array<PrimExpr> conditions{};

    bool CanUsePointStore(const ValueContext &ctx) const {
      if (!is_write || ctx.mapping.logical_extent != 1)
        return false;
      bool masked = false;
      for (const PrimExpr &condition : conditions)
        masked |= !AnalyzeValue(condition, ctx).result.IsScalar();
      auto info = AnalyzeValue(store_value, ctx).result;
      return info.CanUsePointStore(store_value, ctx.mapping.logical_extent,
                                   masked);
    }
  };
  struct ValueOperation {
    PrimExpr expr;
    Map<Var, PrimExpr> bind_env;
    Optional<Var> binding;
    Array<For> serial_loops;
    std::shared_ptr<arith::Analyzer> scope;
  };
  std::vector<Access> accesses;
  std::vector<ValueOperation> value_operations;
  Array<PrimExpr> serial_bounds;
  Array<Var> metadata_inputs;

  void VisitStmt_(const ForNode *op) final {
    Map<Var, PrimExpr> saved = bind_env_;
    if (op->kind == ForKind::kSerial) {
      auto visit_bound = [&](const PrimExpr &bound) {
        serial_bounds.push_back(bound);
        VisitExpr(bound);
      };
      visit_bound(op->min);
      visit_bound(op->extent);
      if (op->step)
        visit_bound(op->step.value());
      // Candidates revisit accesses after collection. Share one snapshot of
      // the enclosing bounds across all accesses in this loop body.
      auto outer = scope_;
      scope_ = outer->Clone();
      scope_->Bind(op->loop_var, Range::FromMinExtent(op->min, op->extent));
      serial_loops_.push_back(GetRef<For>(op));
      VisitStmt(op->body);
      serial_loops_.pop_back();
      scope_ = std::move(outer);
    } else {
      tirx::StmtExprVisitor::VisitStmt_(op);
    }
    bind_env_ = std::move(saved);
  }

  void VisitStmt_(const IfThenElseNode *op) final {
    auto env = bind_env_;
    CollectValueOperation_(op->condition);
    conditions_.push_back(op->condition);
    VisitExpr(op->condition);
    VisitStmt(op->then_case);
    bind_env_ = env;
    if (op->else_case)
      VisitStmt(op->else_case.value());
    bind_env_ = std::move(env);
    conditions_.pop_back();
  }

  // Conditional indexed access used to exclude a candidate, including
  // loads in an If or Select predicate. Track those sites for lane ownership.
  void VisitExpr_(const SelectNode *op) final {
    conditions_.push_back(op->condition);
    tirx::StmtExprVisitor::VisitExpr_(op);
    conditions_.pop_back();
  }

  void VisitStmt_(const BufferStoreNode *op) final {
    if (!storage_.IsOrdinary(op->buffer)) {
      accesses.push_back({op->buffer, op->indices, /*is_write=*/true,
                          !conditions_.empty() || op->predicate.defined(),
                          bind_env_, serial_loops_, scope_, op->value,
                          conditions_});
      CollectAddress_(op->buffer, op->indices);
    }
    CollectValueOperation_(op->value);
    tirx::StmtExprVisitor::VisitStmt_(op);
  }
  void VisitExpr_(const BufferLoadNode *op) final {
    if (!storage_.IsOrdinary(op->buffer)) {
      accesses.push_back({op->buffer, op->indices, /*is_write=*/false,
                          !conditions_.empty() || op->predicate.defined(),
                          bind_env_, serial_loops_, scope_});
      CollectAddress_(op->buffer, op->indices);
    }
    tirx::StmtExprVisitor::VisitExpr_(op);
  }
  void VisitStmt_(const BindNode *op) final {
    // Flat sequence semantics (same as the consumers): the value is
    // visited *before* the var is registered, so a self reference is not
    // in scope; every bind — including load-valued ones — is registered
    // so ResolveIndexAliases can apply its loaded-value identity rule
    // along alias chains.
    tirx::StmtExprVisitor::VisitStmt_(op);
    CollectValueOperation_(op->value, op->var);
    bind_env_.Set(op->var, op->value);
  }
  void VisitStmt_(const EvaluateNode *op) final {
    CollectValueOperation_(op->value);
    tirx::StmtExprVisitor::VisitStmt_(op);
  }
  void VisitStmt_(const AttrStmtNode *op) final {
    // Nested statement scope (mirror of the consumers' rule):
    // binds defined inside an AttrStmt body must not leak to later
    // siblings, while outer binds stay visible inside.
    Map<Var, PrimExpr> saved = bind_env_;
    tirx::StmtExprVisitor::VisitStmt_(op);
    bind_env_ = std::move(saved);
  }

private:
  void CollectValueOperation_(const PrimExpr &value,
                              Optional<Var> binding = std::nullopt) {
    // AnalyzeValue plans the entire computation, including Select arms and
    // comparisons. It stops at loads, whose addresses are collected separately.
    if (!binding && (value.as<BufferLoadNode>() || value.as<VarNode>() ||
                     value.as<IntImmNode>() || value.as<FloatImmNode>()))
      return;
    value_operations.push_back(
        {value, bind_env_, binding, serial_loops_, scope_});
  }

  void CollectAddressValues_(const PrimExpr &value) {
    // Check predicates and floating computations as values. Integer
    // coordinates, including the arms of a Select, use the offset planner.
    PreOrderVisit(value, [&](const ObjectRef &node) {
      auto expr = node.as<PrimExpr>();
      if (!expr || node.as<BufferLoadNode>())
        return false;
      const auto *cast = node.as<CastNode>();
      if (IsFloatFamily(expr->dtype()) ||
          (cast && IsFloatFamily(cast->value.dtype()))) {
        CollectValueOperation_(*expr);
        return false;
      }
      if (const auto *select = node.as<SelectNode>()) {
        CollectValueOperation_(select->condition);
        CollectAddressValues_(select->true_value);
        CollectAddressValues_(select->false_value);
        return false;
      }
      return true;
    });
  }

  void CollectAddress_(const Buffer &buffer, const Array<PrimExpr> &indices) {
    for (const PrimExpr &index : indices)
      CollectAddressValues_(index);
    // Buffer visitors see the indices but not metadata at a use site.
    // A view's address can contain another load with its own offset plan.
    for (const PrimExpr &expr : PtoAddressMetadata(buffer, indices)) {
      for (const Var &var : UndefinedVars(expr))
        if (!bind_env_.count(var))
          metadata_inputs.push_back(var);
      CollectAddressValues_(expr);
      VisitExpr(expr);
    }
  }

  const ParallelStorageQuery &storage_;
  Array<PrimExpr> conditions_;
  std::shared_ptr<arith::Analyzer> scope_;
  Map<Var, PrimExpr> bind_env_;
  Array<For> serial_loops_;
};

std::string CheckValueOperation(const PtoAccessCollector::ValueOperation &op,
                                const Var &axis,
                                const PtoInverseMapping &mapping,
                                ValueScope values,
                                const ParallelStorageQuery &storage,
                                ValueScope *bindings) {
  for (const For &loop : mapping.serial_loops)
    values.Define(loop->loop_var);
  ValueContext context{values,      axis, mapping,  op.scope.get(),
                       op.bind_env, true, &storage, bindings};
  try {
    auto info = AnalyzeValue(op.expr, context).result;
    if (op.binding) {
      if (context.IsScalarIndexBind(*op.binding, op.expr, info))
        info.kind = ValueKind::kScalar;
      bindings->Define(*op.binding, info.kind);
    }
  } catch (const PtoAnalysisError &err) {
    return err.what();
  }
  return {};
}

// 2D layout candidate. Both dimensions are tried with their canonical mapping
// — selected coordinate `q * L + lane`, the other coordinate left as-is — over
// the bound lane/chunk/kept ranges. Verify and Vectorize consume the same
// address analysis and indexed offset plan as layout inference.
// A full-width register operand can require gather/scatter even for
// logically continuous addresses or a uniform load.
// Candidates must support offset generation before entering cost comparison.
// Verify remains responsible for the complete program contract.
// Layout-inference code reports construct-time failures as
// LoopLayoutInjectiveException (the type LayoutInference catches to discard
// an attempt), while the shared padding helper speaks PtoAnalysisError;
// translate here so all three call sites share one helper.
std::pair<int64_t, int64_t> CheckedPaddingForInference(int64_t extent,
                                                       int64_t lanes) {
  try {
    return CheckedPtoPadding(extent, lanes);
  } catch (const PtoAnalysisError &err) {
    throw LoopLayoutInjectiveException(err.what());
  }
}

enum class ParallelAxes { kInner, kOuter };

ParallelAxes ChooseParallelAxes(const For &root, const Var &iv, const Var &jv,
                                int64_t M, int64_t N, int64_t lanes,
                                const std::vector<Buffer> &active_allocations,
                                const Map<Var, int> &buffer_versions,
                                arith::Analyzer *analyzer,
                                const pto::ParallelStorageQuery &storage,
                                const PtoLayoutValues &values) {
  PtoAccessCollector collector(storage, analyzer);
  collector(root->body);

  ValueScope entry = values.aliases;
  // UndefinedVars on the loop misses variables used only in view metadata.
  for (const Var &var :
       Concat(UndefinedVars(root, {}), collector.metadata_inputs))
    if (!entry.Lookup(var))
      entry.Define(var);

  PtoInverseMapping common_mapping;
  common_mapping.lanes = lanes;
  SetPtoIndexStorage(&common_mapping, root, values.locals);
  values.aliases.AddVmiRegisters(&common_mapping);
  common_mapping.is_2d = true;
  common_mapping.outer_var = iv;
  common_mapping.inner_var = jv;
  common_mapping.outer_extent = M;
  common_mapping.inner_extent = N;

  const bool lane_dependent = values.lane_dependent_units.count(root);
  struct Candidate {
    int64_t chunk_count = 0;
    int64_t indexed_loads = 0;
    int64_t indexed_stores = 0;
    bool conditional_indexed = false;
    std::string rejection_reason;
  };
  auto analyze_candidate = [&](ParallelAxes axes) {
    const bool select_inner = axes != ParallelAxes::kOuter;
    Candidate candidate;
    const int64_t selected_extent = select_inner ? N : M;
    const Var &selected_var = select_inner ? jv : iv;
    const int64_t kept_extent = select_inner ? M : N;
    const int64_t padded =
        CheckedPaddingForInference(selected_extent, lanes).second;
    candidate.chunk_count = padded / lanes;
    if (kept_extent > std::numeric_limits<int32_t>::max() / padded) {
      candidate.rejection_reason =
          "padded flattened extent overflows the int32 index space";
      return candidate;
    }
    const DataType dtype = selected_var.dtype();
    Var lane("probe_lane", dtype);
    Var q("probe_q", dtype);
    PrimExpr inverse = q * IntImm(dtype, lanes) + lane;
    PtoInverseMapping mapping = common_mapping;
    mapping.lane_var = lane;
    mapping.chunk_var = q;
    mapping.logical_extent = selected_extent;
    mapping.padded_extent = padded;
    mapping.chunk_count = candidate.chunk_count;
    mapping.tail_lanes = selected_extent % lanes;
    mapping.index_expr = inverse;
    mapping.select_inner = select_inner;
    // Vectorization copies serial loop headers verbatim. The selected
    // coordinate disappears, while the kept coordinate remains in scope.
    for (const PrimExpr &bound : collector.serial_bounds) {
      if (UsesVar(bound, [&](const VarNode *var) {
            return var == selected_var.get();
          })) {
        candidate.rejection_reason =
            "serial bound uses a vectorized coordinate";
        return candidate;
      }
    }
    candidate.chunk_count *= kept_extent;
    // Instruction selection needs the register kinds of the visible Binds.
    ValueScope bindings;
    for (const auto &operation : collector.value_operations) {
      mapping.serial_loops = operation.serial_loops;
      candidate.rejection_reason = CheckValueOperation(
          operation, selected_var, mapping, entry, storage, &bindings);
      if (!candidate.rejection_reason.empty()) {
        return candidate;
      }
    }
    for (const auto &access : collector.accesses) {
      try {
        mapping.serial_loops = access.serial_loops;
        ValueScope scope = entry;
        for (const For &loop : mapping.serial_loops)
          scope.Define(loop->loop_var);
        ValueContext ctx{
            scope,           selected_var, mapping,  access.scope.get(),
            access.bind_env, true,         &storage, &bindings};
        const bool point_store = access.CanUsePointStore(ctx);
        const MemoryAccess analysis = AnalyzePtoAddress(
            access.buffer, access.indices, access.is_write, ctx, point_store);
        const bool indexed = analysis.RequiresIndexedInstruction(point_store);
        if (indexed) {
          // A view may be legal for scalar/continuous access but not for an
          // indexed instruction, e.g. when it reinterprets the owner's dtype.
          Buffer allocation = FindAllocationOwner(
              active_allocations, access.buffer, "PTO layout inference");
          IndexedMemoryOwner owner = CheckIndexedMemoryOwner(
              access.buffer, allocation, access.scope.get(),
              "PTO layout inference");
          PlanPtoIndexedAccess(analysis, owner, ctx, buffer_versions);
        } else if (access.is_write && mapping.logical_extent != 1 &&
                   IsOrdinaryUbScope(access.buffer.scope())) {
          if (const char *reason = PtoContinuousStoreAlignmentError(
                  analysis, mapping, access.bind_env, active_allocations,
                  buffer_versions, access.scope.get(), selected_var)) {
            throw PtoAnalysisError(reason);
          }
        }
        // For lane-dependent units, preserve the source mapping even if a
        // saved mask changed the instruction needed to implement it.
        const bool source_point =
            mapping.logical_extent == 1 && !access.conditional;
        const bool count_indexed =
            lane_dependent ? analysis.IsLogicallyIndexed(source_point)
                           : indexed;
        if (count_indexed) {
          candidate.conditional_indexed |= access.conditional;
          if (access.is_write) {
            ++candidate.indexed_stores;
          } else {
            ++candidate.indexed_loads;
          }
        }
      } catch (const PtoAnalysisError &err) {
        std::ostringstream oss;
        oss << "buffer `" << access.buffer->name << "` ("
            << (access.is_write ? "store" : "load") << "): " << err.what();
        candidate.rejection_reason = oss.str();
        return candidate;
      }
    }
    return candidate;
  };

  Candidate inner = analyze_candidate(ParallelAxes::kInner);
  Candidate outer = analyze_candidate(ParallelAxes::kOuter);
  const bool prefer_outer = N == 1 && M != 1;
  if (lane_dependent) {
    // Before gather/scatter, only continuous accesses and uniform loads
    // were legal. Keep that choice whenever possible: changing the axis
    // changes which elements contribute to each lane across iterations.
    auto is_direct = [](const Candidate &candidate) {
      return candidate.rejection_reason.empty() &&
             candidate.indexed_loads == 0 && candidate.indexed_stores == 0;
    };
    const bool inner_ok = is_direct(inner);
    const bool outer_ok = is_direct(outer);
    if (inner_ok || outer_ok)
      return outer_ok && (!inner_ok || prefer_outer) ? ParallelAxes::kOuter
                                                     : ParallelAxes::kInner;
    // A newly legal masked access must not displace an existing lane mapping.
    if (inner.rejection_reason.empty() && outer.rejection_reason.empty() &&
        inner.conditional_indexed != outer.conditional_indexed)
      return inner.conditional_indexed ? ParallelAxes::kOuter
                                       : ParallelAxes::kInner;
  }
  auto cost = [](const Candidate &candidate) {
    return std::make_tuple(candidate.chunk_count,
                           candidate.indexed_loads + candidate.indexed_stores,
                           candidate.indexed_stores);
  };
  ParallelAxes selected = ParallelAxes::kInner;
  const Candidate *best = &inner;
  if (!inner.rejection_reason.empty() ||
      (outer.rejection_reason.empty() &&
       (cost(outer) < cost(inner) ||
        (cost(outer) == cost(inner) && prefer_outer)))) {
    best = &outer;
    selected = ParallelAxes::kOuter;
  }
  if (best->rejection_reason.empty())
    return selected;
  std::ostringstream oss;
  oss << "[PTO layout inference] the 2D unit has no vectorizable dimension (M="
      << M << ", N=" << N << ", L=" << lanes << "): inner (j) -> "
      << inner.rejection_reason << "; outer (i) -> " << outer.rejection_reason;
  throw LoopLayoutInjectiveException(oss.str());
}

} // namespace

void PtoLayoutValues::AnalyzeLaneDependencies(const Stmt &region, int64_t lanes,
                                              arith::Analyzer *analyzer) {
  LaneDependencyAnalysis(locals, lanes, analyzer,
                         &lane_dependent_units)(region);
}

// PTO SIMD lane layout: logical points of the parallel loop are distributed
// over [0, L) lanes. The flattened logical index is
//   1D:      t = i
//   2D:      t = i * N + j (j vectorized) or t = j * M + i (i vectorized)
// with lane = t % L and per-lane chunk position p = t // L; forward_index
// holds p. vectorize_size is fixed at 1 — the per-thread SIMT vector-width
// selection does not apply.
//
// Scope note: this function only *builds* the lane fragment. The full input
// contract (access patterns, dtype, expression whitelist) belongs to
// VerifyParallelToPTO; the checks below are only the minimal conditions
// needed to construct a valid layout, reported as layout-inference errors.
Fragment InferPtoParallelLayout(const For &root, const Range &lane_bounds,
                                const std::vector<Buffer> &active_allocations,
                                const Map<Var, int> &buffer_versions,
                                arith::Analyzer *analyzer,
                                const ParallelStorageQuery &storage,
                                const PtoLayoutValues &values) {
  PtoParallelLoopCollector loop_collector;
  loop_collector(root);
  const Array<IterVar> &loop_vars = loop_collector.loop_vars;

  const int64_t *lanes_ptr = as_const_int(lane_bounds->extent);
  ICHECK(lanes_ptr != nullptr && *lanes_ptr > 0)
      << "[PTO layout inference] lane count must be a positive compile-time "
         "constant, got "
      << lane_bounds->extent;
  int64_t lanes = *lanes_ptr;

  // Loop extents must be compile-time constants. Keep the
  // int64 value: narrowing here would silently truncate large static
  // extents.
  std::vector<int64_t> extents;
  for (const auto &iv : loop_vars) {
    const int64_t *ext = as_const_int(iv->dom->extent);
    ICHECK(ext != nullptr && *ext > 0)
        << "[PTO layout inference] requires positive compile-time constant "
           "loop "
           "extents, got "
        << iv->dom->extent << " for loop " << iv->var->name_hint;
    ICHECK(is_zero(iv->dom->min))
        << "[PTO layout inference] requires loop min = 0, got " << iv->dom->min
        << " for loop " << iv->var->name_hint;
    extents.push_back(*ext);
  }
  ICHECK(loop_vars.size() == 1u || loop_vars.size() == 2u)
      << "[PTO layout inference] supports a 1D T.Parallel or a two-layer "
         "Parallel nest; got "
      << loop_vars.size() << " layers";

  // 1D mapping: t = i, lane = i % L,
  // forward_index = [i // L]. A non-divisible extent E is padded to
  // P = ceil(E/L)*L in the *fragment input space only* — the IterVar extent
  // below is the padded one, while buffer addresses keep using the real
  // extents/strides (the tail's readable range is a caller precondition).
  DataType idx_dtype = loop_vars[0]->var.dtype();
  PrimExpr flattened;
  // The forward vars handed to the Fragment constructor: the selected
  // dimension's IterVar is padded up to P so the thread extent L times the
  // chunk extent P/L covers the padded input space bijectively; the kept
  // dimension keeps its original extent.
  Array<IterVar> frag_vars;
  if (loop_vars.size() == 1u) {
    const int64_t E = extents[0];
    const auto [pad, P] = CheckedPaddingForInference(E, lanes);
    frag_vars = loop_vars;
    if (pad != 0) {
      // Reuse the loop var; only the input-space extent is padded.
      frag_vars.Set(0, IterVar(Range::FromMinExtent(make_zero(idx_dtype),
                                                    IntImm(idx_dtype, P)),
                               loop_vars[0]->var, IterVarType::kDataPar));
    }
    flattened = frag_vars[0]->var;
  } else {
    // 2D mapping: the vectorized dimension is
    // chosen from the buffer accesses (indices + strides), then the
    // logical space is flattened as t = i * P_N + j (j vectorized) or
    // t = j * P_M + i (i vectorized), where P_* is the *padded* selected
    // extent — the flattened global position p lives in [0, K*Q*L) over the
    // padded input space. Both extents stay compile-time constants.
    const int64_t M = extents[0];
    const int64_t N = extents[1];
    const Var &i_var = loop_vars[0]->var;
    const Var &j_var = loop_vars[1]->var;
    const ParallelAxes axes =
        ChooseParallelAxes(root, i_var, j_var, M, N, lanes, active_allocations,
                           buffer_versions, analyzer, storage, values);
    const bool select_inner = axes != ParallelAxes::kOuter;
    const int64_t sel_extent = select_inner ? N : M;
    // Shared checked padding for the selected dimension.
    const auto [pad, P_sel] = CheckedPaddingForInference(sel_extent, lanes);
    frag_vars = loop_vars;
    if (pad != 0) {
      frag_vars.Set(select_inner ? 1 : 0,
                    IterVar(Range::FromMinExtent(make_zero(idx_dtype),
                                                 IntImm(idx_dtype, P_sel)),
                            select_inner ? j_var : i_var,
                            IterVarType::kDataPar));
    }
    flattened = select_inner ? i_var * IntImm(idx_dtype, P_sel) + j_var
                             : j_var * IntImm(idx_dtype, P_sel) + i_var;
  }
  PrimExpr lane = FloorMod(flattened, IntImm(idx_dtype, lanes));
  PrimExpr chunk = FloorDiv(flattened, IntImm(idx_dtype, lanes));
  Var rep_var;
  IterVar rep_iter =
      IterVar(Range::FromMinExtent(make_zero(idx_dtype), IntImm(idx_dtype, 1)),
              rep_var, IterVarType::kDataPar);
  auto fragment = Fragment(frag_vars, {chunk}, lane, rep_iter)
                      ->BindThreadRange(lane_bounds);

  // The fragment must not only be forward-injective: Vectorize consumes it
  // through Fragment::InverseWithLevel, so a layout that cannot be inverted
  // with the expected level has to fail here, closest to its construction,
  // not deep inside the vectorize pass.
  try {
    auto inverse_info = fragment->InverseWithLevel(
        /*require_padding_guard=*/false);
    ICHECK(inverse_info.second == arith::IterMapLevel::Bijective)
        << "[PTO layout inference] PTO lane layout must invert at "
           "Bijective level, got "
        << static_cast<int>(inverse_info.second) << " for "
        << fragment->DebugOutput();
  } catch (const ffi::Error &err) {
    std::ostringstream oss;
    oss << "[PTO layout inference] lane layout cannot be inverted by "
           "InverseWithLevel: "
        << fragment->DebugOutput() << "\n  error: " << err.what()
        << "\n  loop AST: " << root;
    throw LoopLayoutInjectiveException(oss.str());
  }

  return fragment;
}

} // namespace pto
} // namespace tl
} // namespace tvm
