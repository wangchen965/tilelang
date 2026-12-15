// Copyright (c) Tile-AI Corporation.
// Licensed under the MIT License.

/*!
 * \file verify_parallel_to_pto.cc
 * \brief Read-only input-contract verification for the PTO Parallel
 * vectorize path. Runs on the PTO target only.
 *
 * The pass checks every SIMD_VF block with T.Parallel, reduce or fill for
 * the *conversion capability* of its structured source TIR: lanes validity,
 * loop structure/ranges, lane fragment presence and invertibility,
 * per-access patterns (continuous / lane-uniform / indexed), the value-expression
 * whitelist, element dtype constraints, nested If/Serial structure and
 * region-level rules (no GM access, no mixed hand-written VMI, no threadIdx
 * binding). Only trivial access predicates are admitted in units. TIR legality
 * (defined references, scope correctness) belongs to the frontend/TIR checks;
 * this pass only tracks the definitions the PTO lane/metadata classification
 * needs, including symbolic dimensions of parameter buffers at function entry.
 * Symbolic analysis environments (bind classification, serial loop
 * variables, metadata lane use) are saved and restored per statement scope
 * so the two arms of an If start from their parent environment. The first
 * error terminates compilation with a `[VerifyParallelToPTO]` diagnostic.
 *
 * Pure hand-written VMI regions without high-level operations and SIMT_VF
 * blocks are skipped entirely. Direct tile operations use the VF lanes
 * annotation independently of any neighboring Parallel unit.
 */

#include <tvm/tirx/analysis.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <functional>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <vector>

#include "../../transform/common/attr.h"
#include "../op/builtin.h"
#include "buffer_version.h"
#include "parallel_to_pto_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;
namespace pto_analysis = ::tvm::tl::pto;

namespace {

class VerifyParallelToPTOImpl : public StmtExprVisitor {
public:
  void Verify(const PrimFunc &f) {
    storage_.Build(f->body);
    storage_.ValidateOwnerUses(f->body);
    // Shape expressions introduce free variables at function entry. The host
    // argument binder checks whether the runtime dimensions determine them.
    for (const auto &p : f->params) {
      defs_.insert(p.get());
    }
    for (const auto &kv : f->buffer_map) {
      defs_.insert(kv.second->data.get());
      for (const PrimExpr &dim : kv.second->shape) {
        for (const Var &var : UndefinedVars(dim)) {
          defs_.insert(var.get());
        }
      }
    }
    CollectVolatileAllocs(f->body);
    CollectRemappedUbBuffers(f->body);
    pto::CollectHandleBindTargets(f->body, &handle_bind_targets_);
    VisitStmt(f->body);
  }

private:
  // Layout annotations apply to individual Buffer views.
  void CollectRemappedUbBuffers(const Stmt &body) {
    PostOrderVisit(body, [&](const ObjectRef &n) {
      const auto *block = n.as<SBlockNode>();
      if (block == nullptr) {
        return;
      }
      auto layouts = block->annotations.Get(attr::kLayoutMap);
      if (!layouts) {
        return;
      }
      for (const auto &[buffer, layout] : layouts.value().cast<LayoutMap>()) {
        if (!pto_analysis::IsOrdinaryUbScope(buffer.scope())) {
          continue;
        }
        try {
          if (!pto_analysis::IsLinearUbLayout(buffer, layout)) {
            remapped_ub_buffers_.insert(buffer);
          }
        } catch (const pto_analysis::PtoAnalysisError &err) {
          Fail("layout", err.what());
        }
      }
    });
  }

  pto::ParallelStorageQuery storage_;
  For current_unit_;
  pto::PtoReducerStates reducers_;
  pto::ValueInfoMap region_values_;

  // Function-level pre-scan for AllocBuffer nodes carrying the
  // tirx.volatile annotation. Presence of the annotation marks the
  // allocation volatile (PTO codegen semantics:
  // `annotations.count(tirx::attr::kVolatile)`); a False value is NOT
  // interpreted as opt-out. The buffer *data Var* identity is recorded,
  // so any other Buffer view over the same data is covered as well.
  // Lexical visibility of the var stays with the existing definition
  // checks — this set only answers "is this data volatile".
  void CollectVolatileAllocs(const Stmt &body) {
    PostOrderVisit(body, [&](const ObjectRef &n) {
      if (const auto *alloc = n.as<AllocBufferNode>()) {
        if (alloc->annotations.count(tirx::attr::kVolatile)) {
          volatile_allocs_.insert(alloc->buffer->data.get());
        }
      }
    });
  }

private:
  [[noreturn]] void Fail(const std::string &category,
                         const std::string &message) {
    std::ostringstream oss;
    oss << "[VerifyParallelToPTO] " << category << ": " << message;
    // Diagnostics carry the SIMD_VF/Parallel position. The prefix format
    // above is unchanged; the position is appended so existing
    // category/detail matching keeps working.
    if (!unit_context_.empty()) {
      oss << " [at " << unit_context_ << "]";
    }
    LOG(FATAL) << oss.str();
  }

  // Region-level context — failures between/around units report
  // at least the region (and the lane count once it is known).
  void SetRegionContext() {
    std::ostringstream oss;
    oss << "region #" << current_region_;
    if (current_lanes_ > 0) {
      oss << " (lanes " << current_lanes_ << ")";
    }
    unit_context_ = oss.str();
  }

  // ------------------------------------------------------------------
  // Unified unit discovery — same rules as the vectorize pass:
  // sequential units are allowed; each unit is a 1D Parallel or a
  // two-layer adjacent Parallel nest (2D). A third parallel
  // layer, a Parallel under IfThenElse/While, and other unsupported
  // structures are rejected explicitly.
  // ------------------------------------------------------------------
  int64_t ReadLanes(const SBlockNode *block) {
    auto anno = block->annotations.Get("tl.simdvf_lanes");
    if (!anno.has_value()) {
      Fail("lanes", "SIMD_VF block with high-level operations must carry the "
                    "tl.simdvf_lanes annotation (written by "
                    "T.SimdVF(lanes=...))");
    }
    auto imm = anno.value().try_cast<IntImm>();
    if (!imm.has_value() || imm.value()->dtype != DataType::Int(64)) {
      Fail("lanes", "tl.simdvf_lanes must be an Int64 constant");
    }
    int64_t lanes = imm.value()->value;
    if (lanes != 64 && lanes != 128 && lanes != 256) {
      std::ostringstream oss;
      oss << "T.SimdVF lanes must be one of {64, 128, 256}, got " << lanes;
      Fail("lanes", oss.str());
    }
    return lanes;
  }

  // ------------------------------------------------------------------
  // Region-level checks: everything inside a converting SIMD_VF region
  // must obey the region rules, not just the parallel body.
  // ------------------------------------------------------------------
  class RegionVisitor : public StmtExprVisitor {
  public:
    RegionVisitor(VerifyParallelToPTOImpl *parent,
                  const std::set<const VarNode *> &outer_defs)
        : parent_(parent), outer_defs_(outer_defs) {}

    void VisitStmt_(const EvaluateNode *op) final {
      if (const auto *call_node = op->value.as<CallNode>()) {
        Call call = GetRef<Call>(call_node);
        if (pto_analysis::IsPtoDirectReduce(call) ||
            pto_analysis::IsPtoFill(call)) {
          // Only this root call is a supported statement. Its arguments and
          // annotations must still reject any nested direct tile operations.
          StmtExprVisitor::VisitExpr_(call_node);
          return;
        }
      }
      StmtExprVisitor::VisitStmt_(op);
    }
    void VisitStmt_(const BufferStoreNode *op) final {
      CheckScope(op->buffer, /*is_write=*/true);
      // The base visitor skips BufferStore.predicate
      // (stmt_functor.cc:85); accesses inside it must reach the same
      // admission check (the field sits outside the converting Parallel
      // unit, so the unit-level predicate rule cannot cover it).
      if (op->predicate.defined()) {
        VisitExpr(op->predicate.value());
      }
      StmtExprVisitor::VisitStmt_(op);
    }
    void VisitExpr_(const BufferLoadNode *op) final {
      CheckScope(op->buffer, /*is_write=*/false);
      // Same gap for BufferLoad.predicate (expr_functor.cc:36);
      // indices stay with the base visitor.
      if (op->predicate.defined()) {
        VisitExpr(op->predicate.value());
      }
      StmtExprVisitor::VisitExpr_(op);
    }
    void VisitExpr_(const CallNode *op) final {
      Call call = GetRef<Call>(op);
      if (pto_analysis::IsPtoDirectReduce(call) ||
          pto_analysis::IsPtoFill(call)) {
        parent_->Fail("tileop position",
                      "direct reduce and fill/clear must appear as a direct "
                      "Evaluate(Call) statement; Bind values and other nested "
                      "expressions are not supported");
      }
      if (const auto *op_node = op->op.as<OpNode>()) {
        std::string name = op_node->name;
        if (name.rfind("tl.vmi.", 0) == 0) {
          parent_->Fail(
              "mixing",
              "hand-written tl.vmi.* calls cannot be mixed with T.Parallel "
              "inside a converting SIMD_VF block");
        }
      }
      StmtExprVisitor::VisitExpr_(op);
    }
    void VisitStmt_(const AttrStmtNode *op) final {
      if (op->attr_key == tirx::attr::thread_extent) {
        // Name the binding that triggered the rejection: a region can carry
        // several thread_extent scopes and the message must say which one.
        // The prefix says "thread bindings" — this branch also rejects
        // blockIdx bindings, not only threadIdx.
        std::ostringstream oss;
        oss << "thread bindings are not allowed inside a converting "
               "SIMD_VF block (found `thread_extent` on binding `";
        if (const auto *iv = op->node.as<IterVarNode>()) {
          oss << iv->var->name_hint;
        } else {
          oss << op->node;
        }
        oss << "`)";
        parent_->Fail("region", oss.str());
      }
      // The legacy volatile_scope marker declares volatile access
      // semantics that are not currently supported; reject it under the
      // same rule instead of letting it pass as ordinary metadata. Scope
      // note: only markers *inside a converting region* are covered here
      // — a volatile_scope wrapping a whole SIMD_VF block from outside
      // never reaches this visitor and stays accepted.
      if (op->attr_key == tl::attr::volatile_scope) {
        parent_->Fail("memory access",
                      "volatile_scope attribute inside a converting region "
                      "marks accesses volatile; volatile accesses are not "
                      "yet supported");
      }
      // The base visitor only descends into value/body. A
      // PrimExpr held by `node` (metadata) can itself contain buffer
      // accesses (a bare BufferLoad or a composite Add/Cast over one, a
      // view over the same volatile data Var); run the same admission
      // walk over the full expression so those loads reach CheckScope.
      // Non-PrimExpr markers keep the existing contract (the unit-level
      // metadata check rejects containers).
      if (auto ne = op->node.try_cast<ObjectRef>()) {
        if (const auto *pe = ne.value().as<PrimExprNode>()) {
          VisitExpr(GetRef<PrimExpr>(pe));
        }
      }
      StmtExprVisitor::VisitStmt_(op);
    }
    void VisitStmt_(const ForNode *op) final {
      // A For-form thread binding (the public T.thread_binding API
      // constructs exactly this shape) must obey the same region-wide ban
      // as the thread_extent AttrStmt form above — the shared unit scan
      // only rejects wrappers *around* a Parallel, not sibling bindings.
      // This visitor only runs on regions that contain a Parallel, so
      // hand-written VMI regions without one are unaffected. Vectorized
      // sibling loops are intentionally NOT rejected here (out of scope).
      if (op->kind == ForKind::kThreadBinding) {
        std::ostringstream oss;
        oss << "thread bindings are not allowed inside a converting "
               "SIMD_VF block (found ThreadBinding loop on `"
            << op->loop_var->name_hint << "`";
        if (op->thread_binding.defined()) {
          oss << " bound to " << op->thread_binding.value()->thread_tag;
        }
        oss << ")";
        parent_->Fail("region", oss.str());
      }
      bool saved_parallel = in_parallel_;
      in_parallel_ |= op->kind == ForKind::kParallel &&
                      !pto_analysis::UsesExplicitSIMD(op->body);
      StmtExprVisitor::VisitStmt_(op);
      in_parallel_ = saved_parallel;
    }

  private:
    void CheckScope(const Buffer &buffer, bool is_write) {
      // A buffer declared over a pointer a handle Bind produced (Bind(q,
      // A.data); DeclBuffer(B, data=q)) is a view whose storage the lane
      // analysis cannot follow: q may be an external pointer, a reinterpret
      // cast or a laundered copy, and the origin says nothing about where the
      // view really lives. Reject the access itself instead of letting the
      // ordering analysis guess -- a conservative ordering cannot repair an
      // access that should never have been admitted (a volatile read or a
      // cast the ISA cannot perform, for instance).
      if (parent_->handle_bind_targets_.count(buffer->data.get()) != 0) {
        std::ostringstream oss;
        oss << "buffer `" << buffer->name
            << "` is declared over a data pointer bound by a handle Bind, "
               "which is not supported inside a converting region; access the "
               "buffer the pointer came from instead";
        parent_->Fail("memory access", oss.str());
      }
      // Volatile accesses are outside the supported contract
      // (an unused volatile read must not be DCE-deleted, and a live
      // uniform volatile read must not change its read count through the
      // sload+broadcast lowering). The data-Var identity is matched, so
      // any Buffer view over a volatile allocation is covered.
      if (parent_->volatile_allocs_.count(buffer->data.get()) != 0) {
        std::ostringstream oss;
        oss << "buffer `" << buffer->name
            << "` is allocated with the tirx.volatile annotation; volatile "
               "accesses are not yet supported";
        parent_->Fail("memory access", oss.str());
      }
      const std::string &scope = buffer.scope();
      if (scope == "global") {
        std::ostringstream oss;
        oss << "SIMD_VF block must not access GM directly (buffer `"
            << buffer->name << "` has scope global); stage through UB first";
        parent_->Fail("memory access", oss.str());
      }
      // Support UB and ordinary local storage under the private / external
      // read-only contracts checked below. local.fragment, shared.l1 (L1)
      // and other scopes are rejected.
      if (scope != "shared" && scope != "shared.dyn" && scope != "local" &&
          scope != "local.var") {
        std::ostringstream oss;
        oss << "buffer `" << buffer->name << "` has scope `" << scope
            << "`; supported scopes are UB (shared/shared.dyn) and ordinary "
               "local storage (local/local.var), subject to private or "
               "external read-only storage contracts";
        parent_->Fail("memory access", oss.str());
      }
      if ((scope == "local" || scope == "local.var") &&
          !parent_->storage_.IsPrivate(buffer->data) &&
          parent_->storage_.Classify(buffer) == pto::StorageClass::kExternal) {
        // A captured local is passed to the VF by value. Its updates cannot
        // define a value for the caller or a subsequent VF.
        if (is_write && outer_defs_.count(buffer->data.get())) {
          parent_->Fail(
              "memory access",
              "external ordinary storage write: " + std::string(buffer->name) +
                  " was allocated outside this SIMD_VF");
        }
        if (!pto_analysis::IsSupportedElementDType(buffer->dtype) &&
            pto_analysis::IsSupportedScalarDType(buffer->dtype)) {
          parent_->storage_.CheckStorageV1(buffer);
        }
      }
      if (buffer->dtype == DataType::Float4E2M1FN() && in_parallel_ &&
          pto_analysis::IsOrdinaryUbScope(scope)) {
        return; // Packed UB accesses are checked in the Parallel unit.
      }
      // VerifyAccess checks vector element width after address classification.
      if (!pto_analysis::IsSupportedScalarDType(buffer->dtype)) {
        std::ostringstream oss;
        oss << "buffer `" << buffer->name << "` element dtype " << buffer->dtype
            << " is outside the supported PTO buffer dtypes";
        parent_->Fail("dtype", oss.str());
      }
    }
    VerifyParallelToPTOImpl *parent_;
    const std::set<const VarNode *> &outer_defs_;
    bool in_parallel_ = false;
  };

  // ------------------------------------------------------------------
  // Unit-level checks
  // ------------------------------------------------------------------
  class UnitVisitor : public StmtExprVisitor {
  public:
    UnitVisitor(VerifyParallelToPTOImpl *parent, const Var &loop_var,
                const pto_analysis::PtoInverseMapping &mapping,
                const std::set<const VarNode *> &external_defs)
        : parent_(parent), loop_var_(loop_var), mapping_(mapping),
          external_defs_(external_defs), value_infos_(parent->region_values_) {
      // In a 2D unit `loop_var` is the vectorized coordinate; the
      // other one is kept as a serial loop and classifies as uniform.
      if (mapping.is_2d) {
        serial_var_ =
            mapping.select_inner ? mapping.outer_var : mapping.inner_var;
      }
    }

    void VisitStmt_(const AttrStmtNode *op) final {
      // Analyze the *whole* metadata expression with the shared
      // lane-use analysis — composite expressions (Add/Cast over loads)
      // classify correctly, bind identity is preserved, and unknown forms
      // produce a diagnostic instead of a crash. Containers are still
      // rejected.
      auto check_meta_expr = [&](const PrimExpr &meta) {
        // Metadata-mode classification (Sub/FloorMod/compare/StringImm
        // propagate instead of being value-whitelist rejects). A direct
        // loop-variable reference, or a bind whose value converts to a vector,
        // classifies as Varying and is rejected here: the metadata path only
        // remaps scalar var references, so it cannot carry lane semantics.
        pto_analysis::LaneUseContext ctx = MakeLaneUseContext();
        std::string why;
        pto_analysis::LaneUse use =
            pto_analysis::AnalyzeLaneUseMeta(meta, &ctx, &why);
        if (use == pto_analysis::LaneUse::kVarying) {
          parent_->Fail("expression",
                        "AttrStmt metadata depends on lane-varying values; "
                        "metadata cannot yet be given lane semantics");
        }
        if (use == pto_analysis::LaneUse::kUnknown) {
          std::ostringstream oss;
          oss << "AttrStmt metadata cannot be analyzed: " << why;
          parent_->Fail("expression", oss.str());
        }
      };
      // op->node may be an Any holding a PrimExpr; containers and other
      // object kinds are rejected.
      if (auto ne = op->node.try_cast<ObjectRef>()) {
        if (const auto *pe = ne.value().as<PrimExprNode>()) {
          check_meta_expr(GetRef<PrimExpr>(pe));
          VisitExpr(GetRef<PrimExpr>(pe));
        } else {
          parent_->Fail("expression",
                        "AttrStmt metadata must be a PrimExpr (containers "
                        "cannot be given lane semantics)");
        }
      }
      // Non-object metadata (int/str atoms) carries no Var references.
      check_meta_expr(op->value);
      // An AttrStmt body is a nested statement scope — a Bind
      // defined inside it must not leak to later siblings, while outer
      // binds stay visible inside.
      Map<Var, PrimExpr> saved_env = bind_env_;
      WithGroup<arith::ConstraintContext> assumptions;
      pto::EnterPtoAssumption(&assumptions, parent_->analyzer_, op);
      Map<Var, Integer> saved_classified = classified_;
      auto saved_values = value_infos_;
      StmtExprVisitor::VisitStmt_(op);
      bind_env_ = std::move(saved_env);
      classified_ = std::move(saved_classified);
      value_infos_ = std::move(saved_values);
    }
    // The StmtVisitor base class already dispatches several node
    // kinds (AllocBuffer/DeclBuffer/...) so VisitStmtDefault_ alone is
    // not a whitelist. Reject those kinds explicitly.

    void VisitStmt_(const ForNode *op) final {
      // Loop-shell admission: a T.serial loop inside T.Parallel is admitted
      // as a preserved shell (Vectorize copies the loop through and converts
      // only its body). The induction variable is lane-uniform by
      // construction, so it is registered as a uniform definition while the
      // body runs through the same unit-level checks. Neither the shell nor
      // its body depends on the trip count being known at compile time: the
      // bound is copied through verbatim, so a runtime extent is admitted as
      // well. A constant extent must be non-negative; a runtime extent is
      // the program's contract (the same assumption any `for` carries).
      // Non-serial kinds stay rejected at this stage.
      if (op->kind != ForKind::kSerial) {
        parent_->Fail("loop structure",
                      "only T.serial loops inside T.Parallel are supported "
                      "at this stage (pipelined and while loops are "
                      "rejected)");
      }
      // A zero trip count is a legal empty shell, the same semantics a plain
      // `for` has; only a negative constant is rejected.
      const auto *extent_imm = op->extent.as<IntImmNode>();
      if (extent_imm != nullptr && extent_imm->value < 0) {
        parent_->Fail("loop structure",
                      "T.serial inside T.Parallel must not have a negative "
                      "extent");
      }
      if (op->step.defined()) {
        // A non-unit step only changes which values the induction variable
        // takes; the shell stays lane-uniform, so Vectorize copies the step
        // through. Only a constant positive step is admitted (a runtime step
        // would need its own analysis).
        const auto *step_imm = op->step.value().as<IntImmNode>();
        if (step_imm == nullptr || step_imm->value <= 0) {
          parent_->Fail("loop structure",
                        "T.serial inside T.Parallel must have a positive "
                        "constant step at this stage");
        }
      }
      // The shell is copied through verbatim, so a bound that references a
      // lane-varying or unit-local variable would dangle after conversion.
      {
        bool uses_local_var = false;
        const auto probe = [&uses_local_var, this](const PrimExpr &expr) {
          PostOrderVisit(expr, [&uses_local_var, this](const ObjectRef &n) {
            if (const auto *v = n.as<VarNode>()) {
              // The lane variable disappears with the conversion, and a var
              // bound inside the unit is re-bound by Vectorize; either way a
              // copied bound would dangle.
              if (v == loop_var_.get() || bind_env_.count(GetRef<Var>(v))) {
                uses_local_var = true;
              }
            }
            // A bound read from a buffer (such as `T.serial(n[0])`) is out of
            // scope: the shell is copied through verbatim, so the read would be
            // re-evaluated against a buffer the conversion may have rewritten.
            if (n->IsInstance<BufferLoadNode>()) {
              uses_local_var = true;
            }
          });
        };
        probe(op->min);
        probe(op->extent);
        if (op->step.defined()) {
          probe(op->step.value());
        }
        if (uses_local_var) {
          parent_->Fail("loop structure",
                        "T.serial shell bounds must not reference the "
                        "parallel lane variable or a variable bound inside "
                        "the unit (the shell is copied through after those "
                        "variables are gone or re-bound)");
        }
      }
      // A bound that mentions no lane variable is not automatically supported:
      // the shell is copied into the vectorized loop header, so an opaque call
      // would run once per chunk instead of once per source iteration and its
      // result and side effects are unproven. Classify the bounds with the
      // analysis the metadata positions use: supported uniform scalars (kernel
      // parameters, outer serial variables, the 2D kept coordinate) stay
      // admitted, anything varying or unknown is rejected here.
      {
        pto_analysis::LaneUseContext ctx = MakeLaneUseContext();
        const auto admit_bound = [&](const PrimExpr &bound, const char *which) {
          std::string why;
          pto_analysis::LaneUse use =
              pto_analysis::AnalyzeLaneUseMeta(bound, &ctx, &why);
          if (use == pto_analysis::LaneUse::kUniform) {
            return;
          }
          std::ostringstream oss;
          oss << "T.serial shell " << which
              << " must be a lane-uniform scalar expression";
          if (!why.empty()) {
            oss << " (" << why << ")";
          }
          parent_->Fail("loop structure", oss.str());
        };
        admit_bound(op->min, "lower bound");
        admit_bound(op->extent, "extent");
      }
      pto_analysis::ScopedPtoLoopBounds loop_bounds(parent_->analyzer_,
                                                    GetRef<For>(op));
      // Record the range as a fact for the lane/metadata analysis that runs
      // inside the shell body.
      analyzer_.Bind(op->loop_var, Range::FromMinExtent(op->min, op->extent),
                     /*allow_override=*/true);
      Map<Var, PrimExpr> saved_env = bind_env_;
      Map<Var, Integer> saved_classified = classified_;
      classified_.Set(op->loop_var, Integer(0));
      mapping_.serial_loops.push_back(GetRef<For>(op));
      StmtExprVisitor::VisitStmt_(op);
      mapping_.serial_loops.pop_back();
      bind_env_ = std::move(saved_env);
      classified_ = std::move(saved_classified);
    }
    // A conditional is admitted when its condition and both arms are
    // convertible. The condition is an ordinary compute value (whitelist,
    // cast/operation-type rules and lane classification, which also classifies
    // its buffer accesses); the region-wide access checks already cover scope,
    // volatile, dtype and predicates. Both arms are checked from the parent
    // analysis environment: a Bind defined inside one arm is scoped to that
    // arm and cannot leak into the sibling arm or into the statements after the
    // conditional.
    void VisitStmt_(const IfThenElseNode *op) final {
      if (!op->condition.dtype().is_bool()) {
        std::ostringstream oss;
        oss << "if condition must be bool, got " << op->condition.dtype();
        parent_->Fail("type", oss.str());
      }
      CheckComputeValue(op->condition, "if condition");
      VisitExpr(op->condition);
      ++conditional_depth_;
      VisitArmScoped(op->then_case);
      if (op->else_case.defined()) {
        VisitArmScoped(op->else_case.value());
      }
      --conditional_depth_;
    }
    void VisitStmt_(const WhileNode *) final {
      parent_->Fail("loop structure",
                    "while loops inside T.Parallel are not yet supported");
    }
    void VisitStmt_(const SBlockNode *) final {
      parent_->Fail("loop structure",
                    "nested blocks inside T.Parallel are not yet "
                    "supported");
    }
    void VisitStmt_(const SBlockRealizeNode *) final {
      parent_->Fail("loop structure",
                    "nested blocks inside T.Parallel are not yet "
                    "supported");
    }
    void VisitStmt_(const AllocBufferNode *op) final {
      if (parent_->storage_.Classify(op->buffer, parent_->current_unit_) ==
          pto::StorageClass::kPrivate) {
        parent_->storage_.CheckStorageV1(op->buffer);
        external_defs_.insert(op->buffer->data.get());
        return;
      }
      parent_->Fail("loop structure",
                    "buffer allocation inside T.Parallel is not yet "
                    "supported");
    }
    void VisitStmt_(const DeclBufferNode *) final {
      parent_->Fail("loop structure",
                    "buffer declaration inside T.Parallel is not yet "
                    "supported");
    }
    void VisitStmtDefault_(const ffi::Object *op) final {
      // Backstop for kinds the base does not dispatch.
      std::ostringstream oss;
      oss << "statement `" << op->GetTypeKey()
          << "` inside T.Parallel is not yet supported";
      parent_->Fail("loop structure", oss.str());
    }
    void VisitStmt_(const AssertStmtNode *) final {
      parent_->Fail("loop structure",
                    "assert statements inside T.Parallel are not yet "
                    "supported");
    }
    void VisitStmt_(const BindNode *op) final {
      // Bind right-hand sides run the shared compute-value admission
      // (whitelist, cast plans, operation types, lane classification) — the
      // same entry as Evaluate and store values. The classification is
      // registered only after the analysis succeeded.
      pto::ValueInfo info = CheckComputeValue(
          op->value, "bind `" + op->var->name_hint + "` value");
      bind_env_.Set(op->var, op->value);
      classified_.Set(op->var,
                      Integer(info.kind == pto::ValueKind::kScalar ? 0 : 1));
      value_infos_[op->var] = info;
      StmtExprVisitor::VisitStmt_(op);
    }
    void VisitStmt_(const EvaluateNode *op) final {
      // An Evaluate value is a compute value — same admission as a Bind RHS
      // and a store value.
      CheckComputeValue(op->value, "evaluate value");
      StmtExprVisitor::VisitStmt_(op);
    }
    void VisitStmt_(const BufferStoreNode *op) final {
      // The store value runs the shared compute-value admission (whitelist,
      // cast plans, operation types, lane classification). The access itself is
      // checked against the layout; a store does not become supported just
      // because the enclosing If/Serial is supported.
      auto rhs_use = CheckComputeValue(op->value, "store value");
      auto kind =
          parent_->storage_.Classify(op->buffer, parent_->current_unit_);
      if (rhs_use.kind == pto::ValueKind::kScalar &&
          (kind == pto::StorageClass::kPrivate ||
           kind == pto::StorageClass::kUB))
        pto_analysis::CheckBroadcastDType(
            op->value.dtype(), "store to " + std::string(op->buffer->name));
      VerifyAccess(op->buffer, op->indices, /*is_write=*/true, op->predicate);
      if (op->predicate.defined()) {
        VisitExpr(op->predicate.value());
      }
      StmtExprVisitor::VisitStmt_(op);
    }
    void VisitExpr_(const BufferLoadNode *op) final {
      VerifyAccess(op->buffer, op->indices, /*is_write=*/false, op->predicate);
      if (op->predicate.defined()) {
        VisitExpr(op->predicate.value());
      }
      StmtExprVisitor::VisitExpr_(op);
    }

  private:
    // One construction point for the lane-use context. The
    // metadata, operation-type and bind-definition entries share the same
    // definition environment, classification cache and guards.
    pto_analysis::LaneUseContext MakeLaneUseContext() {
      pto_analysis::LaneUseContext ctx;
      ctx.storage_values = &parent_->reducers_.storage_values;
      ctx.value_infos = &value_infos_;
      ctx.storage = &parent_->storage_;
      ctx.unit = parent_->current_unit_;
      ctx.loop_var = loop_var_;
      ctx.mapping = mapping_;
      ctx.analyzer = &analyzer_;
      ctx.bind_env = bind_env_;
      ctx.external_defs = external_defs_;
      ctx.classified = classified_;
      return ctx;
    }

    // Visit one If arm from the parent analysis environment. The definitions
    // of one arm are scoped to that arm: a Bind registered inside cannot make
    // the sibling arm or a later sibling statement classify differently. Serial
    // loop variables register/erase themselves, so no extra loop state is
    // saved here.
    void VisitArmScoped(const Stmt &arm) {
      Map<Var, PrimExpr> saved_env = bind_env_;
      Map<Var, Integer> saved_classified = classified_;
      auto saved_values = value_infos_;
      StmtExprVisitor::VisitStmt(arm);
      bind_env_ = std::move(saved_env);
      classified_ = std::move(saved_classified);
      value_infos_ = std::move(saved_values);
    }

    // One admission entry for every compute-value position (Bind RHS,
    // Evaluate, store value, If condition): whitelist, cast plans, operation
    // types and lane classification. The classification also routes every
    // BufferLoad through the shared address analysis, so an unsupported access
    // in a condition is reported here. `what` is the diagnostic prefix for the
    // position.
    pto::ValueInfo CheckComputeValue(const PrimExpr &value,
                                            const std::string &what) {
      if (auto reason = pto_analysis::FindUnsupportedExprNode(value)) {
        parent_->Fail("expression", what + ": " + reason.value());
      }
      CheckValueCasts(value);
      CheckBinaryOpTypes(value);
      pto_analysis::LaneUseContext ctx = MakeLaneUseContext();
      std::string why;
      pto_analysis::LaneUse use =
          pto_analysis::AnalyzeLaneUse(value, &ctx, &why);
      if (use == pto_analysis::LaneUse::kUnknown) {
        std::ostringstream oss;
        oss << what << " cannot be classified: " << why;
        parent_->Fail("expression", oss.str());
      }
      // Boolean predicates have their own mask lowering.
      if (use == pto_analysis::LaneUse::kUniform && !value.dtype().is_bool() &&
          !pto_analysis::IsSupportedScalarDType(value.dtype())) {
        std::ostringstream oss;
        oss << what << " has unsupported scalar dtype " << value.dtype();
        parent_->Fail("dtype", oss.str());
      }
      if (parent_->reducers_.accumulators.empty())
        return use == pto::LaneUse::kVarying
                   ? pto::ValueInfo::Vmi(mapping_.lanes)
                   : pto::ValueInfo{};
      return pto::AnalyzeComputeValue(value, &ctx);
    }

    /*! The two-operand value nodes, one shared recursion shape: both
     * operands run through the same check, and the arithmetic kinds
     * additionally apply the VMI operation matrix. `vmi_op` carries the
     * kind's VMI op for Add/Sub/Mul/Div (vadd/vsub/vmul/vdiv) and is
     * nullptr for the relational / boolean kinds that Vectorize expresses as
     * vcmp+vsel / vand|vor|vnot (recursion only).
     * The unary Not and the three-operand Select are handled separately
     * by the caller. */
    struct BinaryOperands {
      const char *vmi_op = nullptr;
      DataType dtype;
      PrimExpr a;
      PrimExpr b;
    };

    static std::optional<BinaryOperands> GetBinaryOperands(const PrimExpr &e) {
      if (const auto *n = e.as<AddNode>()) {
        return BinaryOperands{"vadd", n->dtype, n->a, n->b};
      }
      if (const auto *n = e.as<SubNode>()) {
        return BinaryOperands{"vsub", n->dtype, n->a, n->b};
      }
      if (const auto *n = e.as<MulNode>()) {
        return BinaryOperands{"vmul", n->dtype, n->a, n->b};
      }
      if (const auto *n = e.as<DivNode>()) {
        return BinaryOperands{"vdiv", n->dtype, n->a, n->b};
      }
      if (const auto *n = e.as<ModNode>()) {
        return BinaryOperands{"vtruncmod", n->dtype, n->a, n->b};
      }
      PrimExpr rel_a;
      PrimExpr rel_b;
      if (pto::MatchRelational(e, &rel_a, &rel_b) != nullptr) {
        return BinaryOperands{nullptr, e.dtype(), rel_a, rel_b};
      }
      if (const auto *n = e.as<AndNode>()) {
        return BinaryOperands{nullptr, n->dtype, n->a, n->b};
      }
      if (const auto *n = e.as<OrNode>()) {
        return BinaryOperands{nullptr, n->dtype, n->a, n->b};
      }
      return std::nullopt;
    }

    // Per-operation type rules driven by the operands'
    // lane classification. Uniform+Uniform stays scalar (only the base
    // dtype and PTO scalar-support are required); any Varying operand
    // makes the node a vector operation and the VMI op matrix applies.
    // Inner sub-expressions are classified individually, so an int8
    // scalar Mul inside a Varying Add is legal while an int8 vector Mul
    // stays rejected.
    void CheckBinaryOpTypes(const PrimExpr &expr) {
      std::function<void(const PrimExpr &)> check = [&](const PrimExpr &e) {
        // Ordered comparison of bool operands has no lane-mask lowering;
        // only EQ/NE is expressed in the mask domain.
        {
          PrimExpr rel_a;
          PrimExpr rel_b;
          const pto::RelationalKind *rel =
              pto::MatchRelational(e, &rel_a, &rel_b);
          if (rel != nullptr && (rel_a.dtype().is_float4_e2m1fn() ||
                                 rel_b.dtype().is_float4_e2m1fn())) {
            parent_->Fail("dtype", "typed FP4 does not support relational "
                                   "comparisons; convert to bfloat16/float32 "
                                   "first");
          }
          if (rel != nullptr && std::string(rel->cmp) != "eq" &&
              std::string(rel->cmp) != "ne" && rel_a.dtype().is_bool() &&
              rel_b.dtype().is_bool()) {
            parent_->Fail("type", "ordered comparison of bool operands "
                                  "has no lane-mask lowering");
          }
        }
        if (auto bin = GetBinaryOperands(e)) {
          check(bin->a);
          check(bin->b);
          if (bin->vmi_op != nullptr) {
            CheckOneOp(bin->vmi_op, bin->dtype, bin->a, bin->b);
          } else if (const auto *rel =
                         pto::MatchRelational(e, nullptr, nullptr)) {
            CheckComparison(rel->cmp, bin->a, bin->b);
          }
          return;
        }
        if (const auto *div = e.as<FloorDivNode>()) {
          check(div->a);
          check(div->b);
          CheckOneOp("vfloordiv", div->dtype, div->a, div->b);
          return;
        }
        if (const auto *mod = e.as<FloorModNode>()) {
          check(mod->a);
          check(mod->b);
          CheckOneOp("vfloormod", mod->dtype, mod->a, mod->b);
          return;
        }
        if (const auto *cast = e.as<CastNode>()) {
          check(cast->value);
          return;
        }
        if (e.as<BufferLoadNode>() || e.as<VarNode>() || e.as<IntImmNode>() ||
            e.as<FloatImmNode>()) {
          return;
        }
        // Any remaining operation (Select, Min/Max, bitwise, unary, etc.)
        // cannot consume or produce packed FP4 directly.
        auto reject_fp4_operands = [&](const char *op_desc,
                                       std::initializer_list<DataType> dtypes) {
          for (DataType dt : dtypes) {
            if (dt.is_float4_e2m1fn()) {
              parent_->Fail("dtype",
                            std::string("typed FP4 does not support ") +
                                op_desc);
            }
          }
        };
        // Select, like the relational / boolean nodes of
        // GetBinaryOperands, is expressed by Vectorize as vcmp+vsel.
        // Operands recurse through the same check, so lane classification
        // and dtype rules still apply to whatever feeds them.
        if (const auto *sel = e.as<SelectNode>()) {
          if (sel->true_value.dtype().is_bool() ||
              sel->false_value.dtype().is_bool()) {
            parent_->Fail("type", "a bool-valued Select has no vreg lowering");
          }
          reject_fp4_operands(
              "Select", {sel->true_value.dtype(), sel->false_value.dtype()});
          check(sel->condition);
          check(sel->true_value);
          check(sel->false_value);
          auto ctx = MakeLaneUseContext();
          std::string why;
          if (pto_analysis::AnalyzeLaneUse(e, &ctx, &why) ==
              pto_analysis::LaneUse::kVarying) {
            for (const PrimExpr &arm : {sel->true_value, sel->false_value}) {
              if (pto_analysis::AnalyzeLaneUse(arm, &ctx, &why) ==
                  pto_analysis::LaneUse::kUniform) {
                pto_analysis::CheckBroadcastDType(arm.dtype(), "Select arm");
              }
            }
          }
          return;
        }
        if (const auto *notn = e.as<NotNode>()) {
          check(notn->a);
          return;
        }
        // Min/Max require numeric operands in either instruction mode, so a
        // bool result has no lane-mask lowering; their operands must still
        // pass the same type rules here (e.g. the integer-bitwise ban).
        if (const auto *minn = e.as<MinNode>()) {
          if (minn->dtype.is_bool()) {
            parent_->Fail("type", "Min/Max of bool operands has no "
                                  "lane-mask lowering");
          }
          reject_fp4_operands("Min/Max", {minn->dtype});
          check(minn->a);
          check(minn->b);
          CheckMinMax("Min", minn->dtype, minn->a, minn->b);
          return;
        }
        if (const auto *maxn = e.as<MaxNode>()) {
          // Same gate as Min: the compare+select lowering needs a numeric
          // element type.
          if (maxn->dtype.is_bool()) {
            parent_->Fail("type", "Min/Max of bool operands has no "
                                  "lane-mask lowering");
          }
          reject_fp4_operands("Min/Max", {maxn->dtype});
          check(maxn->a);
          check(maxn->b);
          CheckMinMax("Max", maxn->dtype, maxn->a, maxn->b);
          return;
        }
        if (const auto *call = e.as<CallNode>()) {
          Call value_call = GetRef<Call>(call);
          if (pto_analysis::GetPtoBitOp(value_call) !=
                  pto_analysis::PtoBitOp::kNone ||
              pto_analysis::GetPtoMaskLogicOp(value_call)) {
            reject_fp4_operands("bitwise operations", {call->dtype});
            for (const PrimExpr &arg : call->args) {
              reject_fp4_operands("bitwise operations", {arg.dtype()});
              check(arg);
            }
            return;
          }
          if (call->op.same_as(tl::ascend_fdiv())) {
            // CheckPtoValueCall already validated the VMI-only operation.
            // Recurse into both operands without applying scalar Div rules.
            check(call->args[0]);
            check(call->args[1]);
            return;
          }
          if (pto_analysis::GetPtoUnaryOp(value_call)) {
            reject_fp4_operands("unary operations",
                                {call->dtype, call->args[0].dtype()});
            check(call->args[0]);
            CheckOneUnaryOp(Downcast<Op>(call->op)->name.c_str(), call->dtype,
                             call->args[0]);
          }
          return;
        }
      };
      check(expr);
    }

    void CheckComparison(const char *op, const PrimExpr &lhs,
                         const PrimExpr &rhs) {
      auto ctx = MakeLaneUseContext();
      if (std::string err =
              pto_analysis::CheckPtoComparison(op, lhs, rhs, &ctx);
          !err.empty()) {
        parent_->Fail("dtype", err);
      }
    }

    void CheckMinMax(const char *op, DataType dtype, const PrimExpr &lhs,
                     const PrimExpr &rhs) {
      if (!pto_analysis::IsSupportedElementDType(dtype)) {
        std::ostringstream oss;
        oss << op << " on " << dtype
            << " is not supported by the base element dtype rule";
        parent_->Fail("dtype", oss.str());
      }
      auto ctx = MakeLaneUseContext();
      if (std::string err =
              pto_analysis::CheckPtoFloatMinMax(op, dtype, lhs, rhs, &ctx);
          !err.empty()) {
        parent_->Fail("dtype", err);
      }
    }

    void CheckOneUnaryOp(const char *op_name, DataType dtype,
                         const PrimExpr &arg) {
      pto_analysis::LaneUseContext ctx = MakeLaneUseContext();
      std::string why;
      pto_analysis::LaneUse a = pto_analysis::AnalyzeLaneUse(arg, &ctx, &why);
      if (a == pto_analysis::LaneUse::kUnknown) {
        return;
      }
      const bool vector_op = a == pto_analysis::LaneUse::kVarying;
      if (pto_analysis::IsSupportedFloat8(dtype)) {
        std::ostringstream oss;
        oss << op_name << " on "
            << (vector_op ? "lane-varying " : "lane-uniform ") << dtype
            << " is not supported (FP8 arithmetic is out of scope; convert "
               "to float32 explicitly first)";
        parent_->Fail("dtype", oss.str());
      }
      if (vector_op) {
        if (!pto_analysis::IsSupportedVectorUnaryOp(op_name, dtype)) {
          std::ostringstream oss;
          oss << op_name << " on " << dtype
              << " elements is not supported by the VMI operation matrix";
          parent_->Fail("dtype", oss.str());
        }
        return;
      }
      if (pto_analysis::IsFloatFamily(dtype) &&
          pto_analysis::ContainsRuntimeValue(arg)) {
        std::ostringstream oss;
        oss << op_name << " on " << dtype
            << " is a runtime lane-uniform float computation; it stays "
               "scalar inside SIMD_VF (no scalar float ALU by design). "
               "Compute it outside the SimdVF region or vectorize it across "
               "lanes";
        parent_->Fail("dtype", oss.str());
      }
    }

    void CheckOneOp(const char *op_name, DataType dtype,
                           const PrimExpr &lhs, const PrimExpr &rhs) {
      pto_analysis::LaneUseContext ctx = MakeLaneUseContext();
      pto_analysis::LaneUse a =
          pto_analysis::AnalyzeLaneUse(lhs, &ctx, nullptr);
      pto_analysis::LaneUse b =
          pto_analysis::AnalyzeLaneUse(rhs, &ctx, nullptr);
      if (a == pto_analysis::LaneUse::kUnknown ||
          b == pto_analysis::LaneUse::kUnknown) {
        // The operand's access analysis failed (stride/pattern/etc.); the
        // dedicated BufferLoad visitor reports that with the correct
        // category later in this same unit walk. Do not double-report it
        // as a dtype error here.
        return;
      }
      bool vector_op = (a == pto_analysis::LaneUse::kVarying ||
                        b == pto_analysis::LaneUse::kVarying);
      if (std::string_view(op_name) == "vtruncmod" && !dtype.is_int() &&
          !dtype.is_uint()) {
        parent_->Fail("dtype", "T.truncmod requires integer operands in PTO "
                               "T.Parallel");
      }
      // FP8 arithmetic is rejected in both forms, and deliberately before the
      // generic matrix: the conversion matrix admits FP8 operands, so "not in
      // the VMI op matrix" alone would be an opaque reason. No implicit
      // FP8 -> FP32 promotion is inserted either.
      if (pto_analysis::IsSupportedFloat8(dtype)) {
        std::ostringstream oss;
        oss << op_name << " on "
            << (vector_op ? "lane-varying " : "lane-uniform ") << dtype
            << " is not supported (FP8 arithmetic is not supported; convert "
               "to float32 explicitly first)";
        parent_->Fail("dtype", oss.str());
      }
      if (vector_op) {
        // The node emits a VMI op: apply the operation matrix before checking
        // scalar-to-vector broadcast so unsupported element dtypes (e.g., FP4
        // negation lowered as mul by -1) get a clean VerifyParallelToPTO error.
        if (!pto_analysis::IsSupportedVectorBinaryOp(op_name, dtype)) {
          std::ostringstream oss;
          oss << op_name << " on " << dtype
              << " elements is not supported by the VMI operation matrix";
          parent_->Fail("dtype", oss.str());
        }
        if (a == pto_analysis::LaneUse::kUniform)
          pto_analysis::CheckBroadcastDType(lhs.dtype(), op_name);
        if (b == pto_analysis::LaneUse::kUniform)
          pto_analysis::CheckBroadcastDType(rhs.dtype(), op_name);
        return;
      }
      // SIMD_VF has no scalar float ALU, so uniform float arithmetic
      // requires foldable operands. For integer scalars, PTOAS and BiSheng
      // determine the final instruction and execution scope.
      if (pto_analysis::IsFloatFamily(dtype) &&
          (pto_analysis::ContainsRuntimeValue(lhs) ||
           pto_analysis::ContainsRuntimeValue(rhs))) {
        std::ostringstream oss;
        oss << op_name << " on " << dtype
            << " is a runtime lane-uniform float computation; it stays "
               "scalar inside SIMD_VF (no scalar float ALU by design). "
               "Compute it outside the SimdVF region or vectorize it across "
               "lanes";
        parent_->Fail("dtype", oss.str());
      }
      if (!pto_analysis::IsSupportedScalarDType(dtype)) {
        std::ostringstream oss;
        oss << "scalar " << op_name << " on " << dtype
            << " has an unsupported scalar dtype";
        parent_->Fail("dtype", oss.str());
      }
    }

  public:
    // Unified value-Cast check: called for Bind, Evaluate
    // and store values alike. A Cast is only accepted when PlanValueCast
    // proves a VMI-equivalent conversion (attributes included); Cast
    // nodes inside BufferLoad *indices* are index arithmetic handled by
    // address analysis and are not checked here.
    void CheckValueCasts(const PrimExpr &expr) {
      class CastCheck : public StmtExprVisitor {
      public:
        explicit CastCheck(UnitVisitor *parent) : parent_(parent) {}
        void VisitExpr_(const CastNode *op) final {
          // Classify the *input of this Cast* with the existing lane-use
          // analysis, then hand the explicit kind to the shared planner.
          std::string lane_why;
          auto lane_context = parent_->MakeLaneUseContext();
          pto_analysis::LaneUse use =
              pto_analysis::AnalyzeLaneUse(op->value, &lane_context, &lane_why);
          if (use == pto_analysis::LaneUse::kUnknown) {
            std::ostringstream oss;
            oss << "Cast " << op->value.dtype() << " -> " << op->dtype
                << " cannot classify its input: " << lane_why;
            parent_->parent_->Fail("dtype", oss.str());
            return;
          }
          pto_analysis::CastContext context;
          if (use == pto_analysis::LaneUse::kUniform) {
            context.value_kind = pto_analysis::CastValueKind::kScalar;
            context.logical_lanes = 1;
          } else {
            context.value_kind = pto_analysis::CastValueKind::kVectorVmi;
            context.logical_lanes = parent_->mapping_.lanes;
            if (!parent_->parent_->reducers_.accumulators.empty()) {
              auto ctx = parent_->MakeLaneUseContext();
              auto info = pto::AnalyzeComputeValue(op->value, &ctx);
              context = {info.kind, info.logical_lanes};
            }
          }
          std::string why;
          auto plan = pto_analysis::PlanValueCast(op, context, &why);
          if (!plan.has_value()) {
            std::ostringstream oss;
            oss << "Cast " << op->value.dtype() << " -> " << op->dtype
                << " has no supported conversion";
            if (!why.empty()) {
              oss << ": " << why;
            }
            parent_->parent_->Fail("dtype", oss.str());
          }
          // Nested value casts each plan independently; annotations are not
          // computation values and are validated by the planner.
          VisitExpr(op->value);
        }
        void VisitExpr_(const BufferLoadNode *) final {
          // Index casts belong to address analysis; do not descend.
        }

      private:
        UnitVisitor *parent_;
      };
      CastCheck checker(this);
      checker(expr);
    }

    void CheckDefinedVars(const PrimExpr &expr, bool planned_address = false) {
      auto is_serial_loop_var = [&](const VarNode *v) {
        for (const For &loop : mapping_.serial_loops) {
          if (v == loop->loop_var.get()) {
            return true;
          }
        }
        return false;
      };
      PostOrderVisit(expr, [&](const ObjectRef &node) {
        const auto *v = node.as<VarNode>();
        if (v == nullptr || v == loop_var_.get() ||
            (planned_address && (v == mapping_.chunk_var.get() ||
                                 v == mapping_.lane_var.get())) ||
            (serial_var_.defined() && v == serial_var_.get()) ||
            external_defs_.count(v) || is_serial_loop_var(v) ||
            bind_env_.count(GetRef<Var>(v))) {
          return;
        }
        parent_->Fail("expression",
                      "variable `" + v->name_hint +
                          "` is used but never defined in this kernel");
      });
    }

    // Select conditions and float computations use the same scalar/vector rules
    // as store values and Bind RHSs, including for continuous accesses. Stop
    // at loads: their indices and physical view metadata are checked when the
    // unit visitor reaches that load.
    void CheckAddressValues(const PrimExpr &address) {
      PreOrderVisit(address, [&](const ObjectRef &node) {
        if (node.as<BufferLoadNode>()) {
          return false;
        }
        if (auto value = node.as<PrimExpr>()) {
          if (const auto *select = value->as<SelectNode>()) {
            CheckComputeValue(select->condition, "address Select condition");
          }
          const auto *cast = value->as<CastNode>();
          if (!pto_analysis::IsFloatFamily(value->dtype()) &&
              !(cast && pto_analysis::IsFloatFamily(cast->value.dtype()))) {
            return true;
          }
          CheckComputeValue(*value, "address value");
          return false;
        }
        return true;
      });
    }

    void VerifyFp4Access(const pto_analysis::MemoryAccess &access,
                         const Optional<PrimExpr> &predicate) {
      const Buffer &buffer = access.buffer;
      if (mapping_.lanes != 128 && mapping_.lanes != 256) {
        parent_->Fail("memory access",
                      "typed FP4 pair copy and packed conversions require "
                      "logical VL=128 or 256");
      }
      if (mapping_.logical_extent % 2 != 0) {
        parent_->Fail("memory access",
                      "typed FP4 requires an even logical length");
      }
      if ((predicate && !is_one(*predicate)) ||
          (access.is_write && conditional_depth_ > 0)) {
        parent_->Fail(
            "memory access",
            "typed FP4 Parallel requires an unconditional paired copy or "
            "a direct BF16/FP4 conversion at the UB access");
      }
      if (access.pattern != pto_analysis::AccessPattern::kContinuous) {
        parent_->Fail("memory access", "FP4 access to `" +
                                           std::string(buffer->name) +
                                           "` requires contiguous addresses");
      }
      pto_analysis::CheckPtoFp4Access(
          access, loop_var_, mapping_, parent_->active_allocations_,
          parent_->analyzer_, parent_->buffer_versions_, bind_env_);
    }

    void VerifyAccess(const Buffer &buffer, const Array<PrimExpr> &indices,
                      bool is_write, const Optional<PrimExpr> &predicate) {
      if (parent_->remapped_ub_buffers_.count(buffer)) {
        parent_->Fail("layout", "Parallel access to `" +
                                    std::string(buffer->name) +
                                    "` requires a linear UB layout");
      }
      if (predicate.defined()) {
        // Check references before simplification can erase them. Use only
        // the expression itself, without Bind substitution or loop ranges.
        CheckDefinedVars(predicate.value());
        arith::Analyzer probe;
        if (!is_one(probe.Simplify(predicate.value()))) {
          parent_->Fail("memory access",
                        "non-trivial access predicate: buffer `" + buffer->name +
                            "` carries an access predicate that is not provably true");
        }
      }
      if (pto::AnalyzeReducerAccess(parent_->reducers_, buffer, indices,
                                    parent_->storage_, &analyzer_, bind_env_)
              .defined())
        return;
      if (parent_->reducers_.storage_values.count(buffer->data)) {
        parent_->storage_.ResolveSlot(buffer, indices, &analyzer_, bind_env_);
        if (is_write)
          parent_->Fail(
              "memory access",
              "PTO reducer result/seed cannot be written inside Parallel");
        return;
      }
      auto kind = parent_->storage_.Classify(buffer, parent_->current_unit_);
      if (kind == pto::StorageClass::kPrivate ||
          kind == pto::StorageClass::kExternal) {
        parent_->storage_.ResolveSlot(buffer, indices, &analyzer_, bind_env_);
        if (is_write && kind == pto::StorageClass::kExternal)
          parent_->Fail("memory access", "external ordinary storage write: " +
                                             std::string(buffer->name));
        return;
      }
      for (const PrimExpr &index : indices) {
        // Check the original coordinates before simplification or alias
        // resolution can erase a reference to a sibling branch's Bind.
        CheckDefinedVars(index);
        CheckAddressValues(index);
      }
      try {
        const bool packed = buffer->dtype == DataType::Float4E2M1FN();
        auto access = pto_analysis::AnalyzeBufferAccess(
            buffer, indices, is_write, loop_var_, mapping_, bind_env_);
        if (packed) {
          VerifyFp4Access(access, predicate);
        }
        if ((is_write ||
             access.pattern != pto_analysis::AccessPattern::kLaneUniform) &&
            !pto_analysis::IsSupportedStorageElementDType(buffer->dtype)) {
          std::ostringstream oss;
          oss << "buffer `" << buffer->name << "` element dtype "
              << buffer->dtype << " is not supported for vector "
              << (is_write ? "stores" : "loads");
          parent_->Fail("dtype", oss.str());
        }
        if (parent_->NeedsIndexedAccess(access, loop_var_, mapping_, bind_env_)) {
          if (access.pattern == pto_analysis::AccessPattern::kContinuous) {
            // Flattening for the scatter fallback would hide an invalid
            // coordinate, e.g. column 1 of a (128, 1) destination.
            for (size_t axis = 0; axis < access.source_indices.size(); ++axis) {
              const PrimExpr &index = access.source_indices[axis];
              if (analyzer_.CanProve(index < 0) ||
                  analyzer_.CanProve(index >= buffer->shape[axis])) {
                std::ostringstream msg;
                msg << "scatter destination has a provably out-of-bounds index"
                    << " on axis " << axis;
                parent_->Fail("memory access", msg.str());
              }
            }
          }
          Buffer allocation = pto_analysis::FindAllocationOwner(
              parent_->active_allocations_, buffer, "VerifyParallelToPTO");
          pto_analysis::IndexedMemoryOwner owner =
              pto_analysis::CheckIndexedMemoryOwner(buffer, allocation,
                                                    parent_->analyzer_,
                                                    "VerifyParallelToPTO");
          pto_analysis::PtoIndexedAccessPlan plan =
              pto_analysis::PlanPtoIndexedAccess(
                  access, owner, loop_var_, mapping_, parent_->analyzer_,
                  parent_->buffer_versions_, bind_env_);
          // View metadata can introduce Var references absent from the index
          // array. Check the base and offsets returned by the shared planner.
          CheckDefinedVars(plan.base, true);
          CheckDefinedVars(plan.offsets, true);
        }
        // Buffer visitors skip view metadata at use sites. Validate each
        // participating origin/stride as an address expression, including
        // reads from other buffers, for scalar and vector accesses alike.
        auto check_metadata = [&](const PrimExpr &expr) {
          if (expr.as<IntImmNode>())
            return;
          CheckDefinedVars(expr);
          CheckAddressValues(expr);
          if (!pto_analysis::IsSupportedAddressExpr(expr)) {
            parent_->Fail("expression",
                          "buffer `" + std::string(buffer->name) +
                              "` view metadata contains an unsupported "
                              "call or index load");
          }
          RegionVisitor metadata_accesses(parent_, external_defs_);
          metadata_accesses(expr);
          VisitExpr(expr);
        };
        for (const PrimExpr &expr :
             pto_analysis::PtoAddressMetadata(buffer, indices)) {
          check_metadata(expr);
        }
      } catch (const pto_analysis::PtoAnalysisError &err) {
        std::ostringstream oss;
        if (buffer->dtype.is_float4_e2m1fn() &&
            std::string_view(err.what()).rfind("FP4 ", 0) != 0) {
          oss << "FP4 contiguous access to ";
        }
        oss << "buffer `" << buffer->name << "`: " << err.what();
        parent_->Fail("memory access", oss.str());
      }
    }

    VerifyParallelToPTOImpl *parent_;
    const Var &loop_var_;
    /*! 2D only — the non-vectorized coordinate (uniform). */
    Var serial_var_;
    pto_analysis::PtoInverseMapping mapping_;
    arith::Analyzer analyzer_;
    Map<Var, PrimExpr> bind_env_;
    int conditional_depth_ = 0;
    // Classification recorded at each Bind definition
    // (0 = uniform, 1 = varying) for this unit.
    Map<Var, Integer> classified_;
    pto::ValueInfoMap value_infos_;
    // The lexical definition snapshot at the unit's position —
    // params, buffer data pointers, and every definition (outer loop
    // vars, thread_extent bindings, binds, allocations) that is in scope
    // where the unit appears.
    std::set<const VarNode *> external_defs_;
  };

  // Keep flat allocation definitions visible within the enclosing statement
  // sequence, then discard them when that lexical scope ends.
  void VisitStmt(const Stmt &stmt) final {
    if (stmt.as<AllocBufferNode>() || stmt.as<BindNode>()) {
      StmtExprVisitor::VisitStmt(stmt);
      return;
    }
    auto saved_binds = outer_binds_;
    const size_t allocation_mark = active_allocations_.size();
    StmtExprVisitor::VisitStmt(stmt);
    active_allocations_.resize(allocation_mark);
    outer_binds_ = std::move(saved_binds);
  }

  // ------------------------------------------------------------------
  // Scope tracking: every definition — outer serial loop vars,
  // thread_extent bindings, flat binds, buffer allocations/declarations
  // — enters the environment at its lexical position and leaves it when
  // the enclosing scope exits. A unit is verified against a snapshot of
  // this environment at the unit's position, which is exactly the set of
  // external scalars the lane classification may consult.
  // ------------------------------------------------------------------
  void VisitStmt_(const ForNode *op) final {
    pto_analysis::ScopedPtoLoopBounds loop_bounds(analyzer_, GetRef<For>(op));
    if (op->kind != ForKind::kParallel) {
      std::set<const VarNode *> saved = defs_;
      defs_.insert(op->loop_var.get());
      StmtExprVisitor::VisitStmt_(op);
      defs_ = std::move(saved);
      return;
    }
    // A parallel For outside a converting region is not this pass's
    // concern; its iteration var has no ordered single-assignment
    // definition to track here.
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const AttrStmtNode *op) final {
    WithGroup<arith::ConstraintContext> assumptions;
    pto::EnterPtoAssumption(&assumptions, analyzer_, op);
    if (op->attr_key == tl::attr::kBufferVersion) {
      BufferVersionMap saved = buffer_versions_;
      ApplyBufferVersionAttr(GetRef<AttrStmt>(op));
      StmtExprVisitor::VisitStmt_(op);
      buffer_versions_ = std::move(saved);
      return;
    }
    if (op->attr_key == tirx::attr::thread_extent) {
      if (const auto *iv = op->node.as<IterVarNode>()) {
        // blockIdx/cthread bindings (e.g. `with T.Kernel(2) as bx`) are
        // legitimately-defined outer scalars for the attr body. The
        // no-threadIdx-inside-the-converting-region rule is
        // unaffected: it is enforced by the RegionVisitor inside the
        // region, not here.
        // Keep the launch range in the same analyzer used by CheckPtoFill;
        // otherwise a scalar value such as values[bx] is rejected even
        // though bx is provably in [0, thread_extent).
        With<arith::ConstraintContext> launch_bounds(
            analyzer_, iv->var >= 0 && iv->var < op->value);
        std::set<const VarNode *> saved = defs_;
        defs_.insert(iv->var.get());
        StmtExprVisitor::VisitStmt_(op);
        defs_ = std::move(saved);
        return;
      }
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  bool NeedsIndexedAccess(const pto::MemoryAccess &access, const Var &loop_var,
                          const pto::PtoInverseMapping &mapping,
                          const Map<Var, PrimExpr> &bind_env) {
    return access.RequiresIndexedInstruction() ||
           (access.is_write &&
            access.pattern == pto::AccessPattern::kContinuous &&
            pto::PtoContinuousStoreAlignmentError(
                access, loop_var, mapping, bind_env, active_allocations_,
                buffer_versions_, analyzer_, /*check_slot_span=*/false));
  }

  void ApplyBufferVersionAttr(const AttrStmt &attr) {
    for (const auto &[storage, count] : attr->node.cast<BufferVersionMap>()) {
      buffer_versions_.Set(storage, count);
    }
  }

  void VisitStmt_(const BindNode *op) final {
    // Flat sequence semantics: the bound var is visible to all
    // subsequent statements of the enclosing scope; the scope owners
    // above restore the environment on exit.
    // A handle-valued Bind (Bind(q, A.data)) produces a pointer the lane
    // analysis cannot follow; the function-level pre-pass records its target
    // so any view declared over it is rejected by CheckScope. Plain PTO
    // functions without a converting region keep their behaviour.
    defs_.insert(op->var.get());
    if (op->value.dtype().is_scalar() && !op->value.dtype().is_handle() &&
        pto::IsSafelyReevaluableValue(op->value)) {
      outer_binds_.Set(op->var, op->value);
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const AllocBufferNode *op) final {
    // Flat statement (no body): the allocation is visible to the rest of
    // the enclosing scope.
    defs_.insert(op->buffer->data.get());
    active_allocations_.push_back(op->buffer);
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const DeclBufferNode *op) final {
    defs_.insert(op->buffer->data.get());
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const IfThenElseNode *op) final {
    // Branch bodies are independent scopes.
    StmtExprVisitor::VisitExpr(op->condition);
    Map<Var, PrimExpr> saved_binds = outer_binds_;
    {
      WithGroup<arith::ConstraintContext> branch_condition;
      pto::EnterPtoBranchCondition(&branch_condition, analyzer_, op->condition,
                                   /*then_branch=*/true, outer_binds_);
      std::set<const VarNode *> saved = defs_;
      VisitStmt(op->then_case);
      defs_ = std::move(saved);
    }
    outer_binds_ = saved_binds;
    if (op->else_case.defined()) {
      WithGroup<arith::ConstraintContext> branch_condition;
      pto::EnterPtoBranchCondition(&branch_condition, analyzer_, op->condition,
                                   /*then_branch=*/false, outer_binds_);
      std::set<const VarNode *> saved = defs_;
      VisitStmt(op->else_case.value());
      defs_ = std::move(saved);
    }
    outer_binds_ = std::move(saved_binds);
  }

  void VisitStmt_(const WhileNode *op) final {
    StmtExprVisitor::VisitExpr(op->condition);
    std::set<const VarNode *> saved = defs_;
    StmtExprVisitor::VisitStmt(op->body);
    defs_ = std::move(saved);
  }

  void VisitStmt_(const SBlockNode *op) final {
    for (const Buffer &buffer : op->alloc_buffers) {
      active_allocations_.push_back(buffer);
    }
    if (op->name_hint != "SIMD_VF") {
      std::set<const VarNode *> saved = defs_;
      for (const auto &iv : op->iter_vars) {
        defs_.insert(iv->var.get());
      }
      for (const auto &buf : op->alloc_buffers) {
        defs_.insert(buf->data.get());
      }
      StmtExprVisitor::VisitStmt_(op);
      defs_ = std::move(saved);
      return;
    }
    HandleSimdVF(op);
  }

  // ------------------------------------------------------------------
  // SIMD_VF region entry (converting regions only)
  // ------------------------------------------------------------------
  void HandleSimdVF(const SBlockNode *op) {
    // Block-scoped definitions (allocations, iter vars) are in scope for
    // the whole region (supersedes the earlier simd_vf_allocs_ side
    // table).
    std::set<const VarNode *> saved = defs_;
    for (const auto &iv : op->iter_vars) {
      defs_.insert(iv->var.get());
    }
    for (const auto &buf : op->alloc_buffers) {
      defs_.insert(buf->data.get());
    }

    // Shared region scan: same implementation as Vectorize.
    const Stmt &region = op->body;
    pto_analysis::PtoRegionScan scan = pto_analysis::ScanPtoRegion(region);
    if (!scan.has_any_parallel && !scan.has_direct_reduce && !scan.has_fill &&
        !op->annotations.count(attr::kPtoReducerStates)) {
      // Pure hand-written VMI region (possibly with control flow): skipped
      // entirely; no lanes annotation required.
      defs_ = std::move(saved);
      return;
    }
    // Number the converting region for diagnostics. The lane count is
    // reset to unknown first: a failure before this region's own lanes
    // are read must not inherit the previous region's value.
    current_region_ = region_seq_++;
    current_lanes_ = 0;
    SetRegionContext();
    if (scan.has_unsupported_wrapper) {
      Fail("loop structure", scan.issue);
    }
    const std::vector<For> &units = scan.units;

    // Only now is the lanes annotation required.
    int64_t lanes = ReadLanes(op);
    current_lanes_ = lanes;
    SetRegionContext(); // refresh the region context with the lane count

    auto saved_reducers = reducers_;
    auto saved_values = region_values_;
    reducers_ = pto::CollectReducerStates(GetRef<SBlock>(op), storage_);
    region_values_.clear();
    // Region-level checks across the whole converting region.
    RegionVisitor region_visitor(this, saved);
    region_visitor(region);

    // Per-unit checks in order (multiple sequential units OK) against the
    // lexical definition snapshot at each unit's position.
    size_t next_unit = 0;
    WalkRegion(region, units, lanes, &next_unit);
    ICHECK(next_unit == units.size())
        << "[VerifyParallelToPTO] internal error: region walk and unit "
           "scan disagree on the unit count";
    defs_ = std::move(saved);
    reducers_ = std::move(saved_reducers);
    region_values_ = std::move(saved_values);
  }

  // ------------------------------------------------------------------
  // Per-unit checks (structure, ranges, layout)
  // ------------------------------------------------------------------
  void VerifyUnit(const For &unit, int64_t lanes, size_t unit_index) {
    current_unit_ = unit;
    for (const Buffer &buffer : storage_.PrivateAllocations(unit)) {
      storage_.CheckStorageV1(buffer);
      ICHECK(pto_analysis::IsSupportedElementDType(buffer->dtype) &&
             !buffer->dtype.is_bool())
          << "PTO Parallel unsupported private allocation dtype "
          << buffer->dtype << " for " << buffer->name;
      if (buffer.scope() == "local.var")
        pto_analysis::CheckBroadcastDType(buffer->dtype,
                                          "default zero initialization of " +
                                              std::string(buffer->name));
      Buffer promoted = buffer;
      promoted.CopyOnWrite()->dtype = buffer->dtype.with_lanes(lanes);
      if (buffer.scope() == "local.var")
        vmi::ValidateDataSlot(promoted.get(),
                              "PTO Parallel private allocation");
      else
        vmi::ValidateDataArray(promoted.get(),
                               "PTO Parallel private allocation");
    }
    // Full per-unit context for diagnostics.
    {
      std::ostringstream oss;
      oss << "region #" << current_region_ << ", unit #" << unit_index
          << " (loop var `" << unit->loop_var->name_hint << "`, extent "
          << unit->extent << ", lanes " << lanes << ")";
      unit_context_ = oss.str();
    }
    if (!is_zero(unit->min)) {
      std::ostringstream oss;
      oss << "loop min must be 0, got " << unit->min;
      Fail("loop range", oss.str());
    }
    // The lane layout assumes unit stride; a non-unit step
    // changes the set of iteration points and has no supported
    // lowering.
    if (unit->step.defined() &&
        !is_one(analyzer_->Simplify(unit->step.value()))) {
      std::ostringstream oss;
      oss << "T.Parallel step must be 1, got " << unit->step;
      Fail("loop range", oss.str());
    }
    const int64_t *extent = as_const_int(unit->extent);
    if (extent == nullptr || *extent <= 0) {
      std::ostringstream oss;
      oss << "loop extent must be a positive compile-time constant, got "
          << unit->extent;
      Fail("loop range", oss.str());
    }
    if (!unit->annotations.count(attr::kPtoParallelLoopLayout)) {
      Fail("layout", "pto_parallel_loop_layout is missing on the "
                     "outermost T.Parallel");
    }

    // Identify the full loop nest and check every member loop
    // *before* the inversion helper (which relies on constant extents) so
    // an illegal inner loop gets its loop-range diagnostic instead of a
    // raw assertion.
    const ForNode *inner_probe = nullptr;
    if (const auto *body_for = unit->body.as<ForNode>()) {
      if (body_for->kind == ForKind::kParallel) {
        inner_probe = body_for;
      }
    }
    if (inner_probe != nullptr) {
      if (!is_zero(inner_probe->min)) {
        std::ostringstream oss;
        oss << "inner loop min must be 0, got " << inner_probe->min;
        Fail("loop range", oss.str());
      }
      if (inner_probe->step.defined() &&
          !is_one(analyzer_->Simplify(inner_probe->step.value()))) {
        std::ostringstream oss;
        oss << "inner T.Parallel step must be 1, got " << inner_probe->step;
        Fail("loop range", oss.str());
      }
      if (as_const_int(inner_probe->extent) == nullptr) {
        std::ostringstream oss;
        oss << "inner loop extent must be a compile-time constant, got "
            << inner_probe->extent;
        Fail("loop range", oss.str());
      } else if (*as_const_int(inner_probe->extent) <= 0) {
        std::ostringstream oss;
        oss << "inner loop extent must be a positive compile-time constant, "
               "got "
            << inner_probe->extent;
        Fail("loop range", oss.str());
      }
      if (inner_probe->loop_var.dtype() != DataType::Int(32)) {
        std::ostringstream oss;
        oss << "inner loop variable must be int32 (the dtype "
               "LayoutInference produces), got "
            << inner_probe->loop_var.dtype();
        Fail("loop range", oss.str());
      }
    }

    pto_analysis::PtoInverseMapping mapping = [&] {
      try {
        return pto_analysis::InvertPtoLaneLayout(unit);
      } catch (const pto_analysis::PtoAnalysisError &err) {
        Fail("layout", err.what());
        return pto_analysis::PtoInverseMapping();
      }
    }();
    pto::SetPtoIndexStorage(&mapping, storage_.PrivateAllocations(unit));
    if (mapping.lanes != lanes) {
      std::ostringstream oss;
      oss << "layout lanes (" << mapping.lanes
          << ") disagree with tl.simdvf_lanes (" << lanes << ")";
      Fail("lanes", oss.str());
    }

    // A 2D unit is the outermost For of a two-layer adjacent
    // Parallel nest; the unit visitor runs on the innermost compute body
    // (the layout annotation only sits on the outer For). The
    // inner loop's range contract was already enforced by the
    // pre-inversion block above (min/step/extent/dtype), so no per-loop
    // check is repeated here.
    const ForNode *inner = nullptr;
    if (const auto *body_for = unit->body.as<ForNode>()) {
      if (body_for->kind == ForKind::kParallel) {
        inner = body_for;
      }
    }

    // The vectorized coordinate is the selected dimension of a 2D mapping
    // and the single loop var in 1D (the other 2D coordinate stays a
    // serial loop var and classifies as uniform).
    const Var vector_var =
        mapping.is_2d
            ? (mapping.select_inner ? mapping.inner_var : mapping.outer_var)
            : unit->loop_var;
    // The definition snapshot at the unit's lexical position.
    const Stmt &body_to_verify = inner != nullptr ? inner->body : unit->body;
    UnitVisitor unit_visitor(this, vector_var, mapping, defs_);
    unit_visitor(body_to_verify);
  }

  pto::ValueInfo CheckRegionInput(const PrimExpr &value) {
    using pto::ValueKind;
    if (value.as<IntImmNode>() || value.as<FloatImmNode>())
      return {};
    if (const auto *var = value.as<VarNode>()) {
      auto it = region_values_.find(GetRef<Var>(var));
      return it == region_values_.end() ? pto::ValueInfo{} : it->second;
    }
    if (const auto *load = value.as<BufferLoadNode>()) {
      if (load->predicate.defined() && !is_one(load->predicate.value()))
        Fail("memory access", "region-level predicated load is unsupported");
      auto kind = storage_.Classify(load->buffer);
      if (kind == pto::StorageClass::kExternal)
        storage_.ResolveSlot(load->buffer, load->indices, analyzer_);
      else if (kind != pto::StorageClass::kUB)
        Fail("memory access", "unsupported region-level source storage");
      auto it = reducers_.storage_values.find(load->buffer->data);
      if (it != reducers_.storage_values.end()) {
        if (it->second.logical_lanes != 1)
          Fail("expression",
               "VL-lane reducer state cannot be a region-level input");
        return it->second;
      }
      return {};
    }
    Fail("expression",
         "ordinary data arithmetic outside Parallel unit is unsupported");
  }

  void CheckRegionCondition(const PrimExpr &condition, const char *wrapper) {
    SetRegionContext();
    if (reducers_.accumulators.empty())
      return;
    DataType dtype = condition.dtype();
    if (!dtype.is_scalar() ||
        !(dtype.is_bool() || dtype.is_int() || dtype.is_uint()))
      Fail("control flow",
           std::string(wrapper) + " requires a scalar integer predicate");
    // UsesVar also visits the data Var of each BufferLoad. A UB load keeps
    // its scalar storage identity even if a one-lane vstore wrote the value.
    UsesVar(condition, [&](const VarNode *node) {
      Var var = GetRef<Var>(node);
      auto alias = region_values_.find(var);
      auto storage = reducers_.storage_values.find(var);
      if ((alias != region_values_.end() &&
           alias->second.IsVmi()) ||
          (storage != reducers_.storage_values.end() &&
           storage->second.IsVmi())) {
        std::ostringstream message;
        message
            << "region-level " << wrapper << " condition " << condition
            << " depends on VMI value " << var
            << "; use a scalar predicate or compare the result inside Parallel";
        Fail("control flow", message.str());
      }
      return false;
    });
  }

  // Walk the converting region in statement order, mirroring the wrapper
  // kinds DiscoverUnits descends (For/SeqStmt/AttrStmt/SBlock/
  // SBlockRealize). Definitions before a unit (flat binds, serial loop
  // vars, allocations) are registered as encountered so each unit is
  // verified against the environment at its position. Parallel Fors are
  // the discovered units themselves; IfThenElse/While cannot contain
  // units (the scan rejected that), and unit bodies belong to the UnitVisitor.
  void WalkRegion(const Stmt &stmt, const std::vector<For> &units,
                  int64_t lanes, size_t *next_unit) {
    // This walk does not use VisitStmt, so maintain the same allocation
    // scope here. A flat AllocBuffer remains visible to later siblings;
    // allocations inside every other statement expire on leaving it.
    struct AllocationScope {
      std::vector<Buffer> *allocations;
      size_t mark;
      bool restore;
      ~AllocationScope() {
        if (restore) {
          allocations->resize(mark);
        }
      }
    } allocation_scope{&active_allocations_, active_allocations_.size(),
                       stmt.as<AllocBufferNode>() == nullptr};
    if (const auto *for_node = stmt.as<ForNode>()) {
      if (for_node->kind == ForKind::kParallel &&
          !pto_analysis::UsesExplicitSIMD(for_node->body)) {
        ICHECK(*next_unit < units.size() && units[*next_unit].get() == for_node)
            << "[VerifyParallelToPTO] internal error: region walk and "
               "unit scan disagree on unit order";
        VerifyUnit(units[*next_unit], lanes, *next_unit);
        ++*next_unit;
        return;
      }
      std::set<const VarNode *> saved = defs_;
      auto saved_values = region_values_;
      defs_.insert(for_node->loop_var.get());
      pto_analysis::ScopedPtoLoopBounds loop_bounds(analyzer_,
                                                    GetRef<For>(for_node));
      WalkRegion(for_node->body, units, lanes, next_unit);
      defs_ = std::move(saved);
      region_values_ = std::move(saved_values);
      return;
    }
    if (stmt.as<AssertStmtNode>() != nullptr) {
      // No body and no definitions; an assertion inside a unit stays rejected
      // by the unit statement visitor.
      return;
    }
    if (const auto *seq = stmt.as<SeqStmtNode>()) {
      for (const auto &s : seq->seq) {
        WalkRegion(s, units, lanes, next_unit);
      }
      return;
    }
    if (const auto *attr = stmt.as<AttrStmtNode>()) {
      // The body is a nested statement scope.
      WithGroup<arith::ConstraintContext> assumptions;
      pto::EnterPtoAssumption(&assumptions, analyzer_, attr);
      std::set<const VarNode *> saved = defs_;
      auto saved_values = region_values_;
      BufferVersionMap saved_versions = buffer_versions_;
      if (attr->attr_key == tl::attr::kBufferVersion)
        ApplyBufferVersionAttr(GetRef<AttrStmt>(attr));
      WalkRegion(attr->body, units, lanes, next_unit);
      buffer_versions_ = std::move(saved_versions);
      defs_ = std::move(saved);
      region_values_ = std::move(saved_values);
      return;
    }
    if (const auto *block = stmt.as<SBlockNode>()) {
      std::set<const VarNode *> saved = defs_;
      auto saved_values = region_values_;
      for (const auto &iv : block->iter_vars) {
        defs_.insert(iv->var.get());
      }
      for (const auto &buf : block->alloc_buffers) {
        defs_.insert(buf->data.get());
        active_allocations_.push_back(buf);
      }
      WalkRegion(block->body, units, lanes, next_unit);
      defs_ = std::move(saved);
      region_values_ = std::move(saved_values);
      return;
    }
    if (const auto *realize = stmt.as<SBlockRealizeNode>()) {
      std::set<const VarNode *> saved = defs_;
      auto saved_values = region_values_;
      for (const auto &iv : realize->block->iter_vars) {
        defs_.insert(iv->var.get());
      }
      for (const auto &buf : realize->block->alloc_buffers) {
        defs_.insert(buf->data.get());
        active_allocations_.push_back(buf);
      }
      WalkRegion(realize->block->body, units, lanes, next_unit);
      defs_ = std::move(saved);
      region_values_ = std::move(saved_values);
      return;
    }
    if (const auto *bind = stmt.as<BindNode>()) {
      SetRegionContext();
      PrimExpr scalar_source = bind->value;
      bool converts_float = false;
      while (const auto *conversion = scalar_source.as<CastNode>()) {
        DataType from = conversion->value.dtype();
        DataType to = conversion->dtype;
        if (from.is_scalar() && to.is_scalar() && from != to &&
            (from.is_float() || from.is_bfloat16()) &&
            (to.is_float() || to.is_bfloat16())) {
          converts_float = true;
        }
        scalar_source = conversion->value;
      }
      if (converts_float && scalar_source.as<BufferLoadNode>()) {
        Fail("dtype",
             "region-level floating-point casts of UB reads have no scalar "
             "lowering inside SIMD_VF; put the casts directly in T.fill or "
             "use a lane-varying T.Parallel value");
      }
      if (!reducers_.accumulators.empty())
        region_values_[bind->var] = CheckRegionInput(bind->value);
      defs_.insert(bind->var.get());
      return;
    }
    if (const auto *alloc = stmt.as<AllocBufferNode>()) {
      defs_.insert(alloc->buffer->data.get());
      active_allocations_.push_back(alloc->buffer);
      return;
    }
    if (const auto *decl = stmt.as<DeclBufferNode>()) {
      defs_.insert(decl->buffer->data.get());
      return;
    }
    if (const auto *store = stmt.as<BufferStoreNode>()) {
      SetRegionContext();
      if (!reducers_.accumulators.empty()) {
        auto info = CheckRegionInput(store->value);
        if (store->predicate.defined() && !is_one(store->predicate.value()))
          Fail("memory access", "region-level predicated store is unsupported");
        auto kind = storage_.Classify(store->buffer);
        if (kind != pto::StorageClass::kExternal &&
            kind != pto::StorageClass::kUB)
          Fail("memory access", "unsupported region-level destination storage");
        auto data = store->buffer->data;
        if (reducers_.accumulators.count(data)) {
          bool identity = false;
          for (const auto &site : reducers_.finalizes)
            if (site->accumulator->buffer->data.same_as(data))
              identity |= StructuralEqual()(
                  store->value,
                  ReducerV2Identity(site->op, store->buffer->dtype));
          if (!identity)
            Fail("reducer", "accumulator initialization must use its identity");
        } else {
          bool seed = false;
          for (const auto &site : reducers_.finalizes)
            seed |= site->seed.defined() &&
                    site->seed.value()->buffer->data.same_as(data);
          if (seed)
            reducers_.storage_values[data] = info;
          else if (info.IsVmi() &&
                   !reducers_.storage_values.count(data) &&
                   store->buffer.scope() != "shared" &&
                   store->buffer.scope() != "shared.dyn")
            Fail("reducer", "one-lane result requires a VMI destination");
        }
        if (store->buffer.scope() == "local" ||
            store->buffer.scope() == "local.var")
          storage_.ResolveSlot(store->buffer, store->indices, analyzer_);
      }
      return;
    }
    if (const auto *eval = stmt.as<EvaluateNode>()) {
      SetRegionContext();
      if (const auto *call_node = eval->value.as<CallNode>()) {
        Call call = GetRef<Call>(call_node);
        if (pto_analysis::IsPtoDirectReduce(call)) {
          try {
            pto_analysis::CheckPtoDirectReduce(call, analyzer_,
                                               buffer_versions_);
          } catch (const pto_analysis::PtoAnalysisError &error) {
            Fail("reduce", error.what());
          }
        } else if (pto_analysis::IsPtoFill(call)) {
          try {
            pto_analysis::CheckPtoFill(call, analyzer_, buffer_versions_);
          } catch (const pto_analysis::PtoAnalysisError &error) {
            Fail("fill/clear", error.what());
          }
        } else if (!reducers_.accumulators.empty() &&
                   !call->op.same_as(PtoFinalizeReducerOp::Get())) {
          CheckRegionInput(eval->value);
        }
      }
      return;
    }
    if (const auto *ite = stmt.as<IfThenElseNode>()) {
      // A Parallel under control flow is rejected by ScanPtoRegion, so
      // the branches carry plain statements only; branch-local
      // definitions must not leak to later siblings.
      CheckRegionCondition(ite->condition, "If");
      {
        std::set<const VarNode *> saved = defs_;
        auto saved_values = region_values_;
        WalkRegion(ite->then_case, units, lanes, next_unit);
        defs_ = std::move(saved);
        region_values_ = std::move(saved_values);
      }
      if (ite->else_case.defined()) {
        std::set<const VarNode *> saved = defs_;
        auto saved_values = region_values_;
        WalkRegion(ite->else_case.value(), units, lanes, next_unit);
        defs_ = std::move(saved);
        region_values_ = std::move(saved_values);
      }
      return;
    }
    if (const auto *while_node = stmt.as<WhileNode>()) {
      CheckRegionCondition(while_node->condition, "While");
      std::set<const VarNode *> saved = defs_;
      auto saved_values = region_values_;
      WalkRegion(while_node->body, units, lanes, next_unit);
      defs_ = std::move(saved);
      region_values_ = std::move(saved_values);
      return;
    }
  }

  arith::Analyzer root_analyzer_;
  arith::Analyzer *analyzer_ = &root_analyzer_;
  // The lexical definition environment. Supersedes the earlier
  // function-wide external-def union, which missed scoped definitions
  // (blockIdx, outer/VF-internal binds) and leaked sibling-scope loop
  // vars into every unit.
  std::set<const VarNode *> defs_;
  Map<Var, PrimExpr> outer_binds_;
  std::unordered_set<Buffer, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>
      remapped_ub_buffers_;
  // Target Vars of the handle-valued Binds seen anywhere in the function
  // (collected function-wide by CollectHandleBindTargets). A buffer declared
  // over one of these pointers is a view the lane analysis cannot follow, so
  // every access to it is rejected (see CheckScope).
  std::set<const VarNode *> handle_bind_targets_;
  // Data Vars of AllocBuffers annotated tirx.volatile (collected
  // function-wide by CollectVolatileAllocs; identity-matched at every
  // access inside a converting region).
  std::set<const VarNode *> volatile_allocs_;
  // Position of the converting region/unit being checked, for
  // diagnostics.
  int region_seq_ = 0;
  int current_region_ = -1;
  std::string unit_context_;
  // Lane count of the converting region under check (0 when unknown); part of
  // the region/unit diagnostic context.
  int64_t current_lanes_ = 0;
  std::vector<Buffer> active_allocations_;
  BufferVersionMap buffer_versions_;
};

} // namespace

namespace transform {

tvm::transform::Pass VerifyParallelToPTO() {
  auto pass_func = [](PrimFunc f, const IRModule &m,
                      const tvm::transform::PassContext &ctx) {
    auto target = f->GetAttr<Target>(tvm::attr::kTarget);
    if (!target.defined() || !TargetIsPTO(target.value())) {
      return f;
    }
    VerifyParallelToPTOImpl verifier;
    verifier.Verify(f);
    return f;
  };
  return tvm::tirx::transform::CreatePrimFuncPass(pass_func, 0,
                                                  "tl.VerifyParallelToPTO", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.VerifyParallelToPTO",
                        VerifyParallelToPTO);
}

} // namespace transform

} // namespace tl

} // namespace tvm
