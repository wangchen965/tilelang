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
 * per-access patterns (continuous / lane-uniform / indexed), the
 * value-expression whitelist, element dtype constraints, nested If/Serial
 * structure and region-level rules (no GM access, no mixed hand-written VMI, no
 * threadIdx binding). Only trivial access predicates are admitted in units. TIR
 * legality (defined references, scope correctness) belongs to the frontend/TIR
 * checks; this pass only tracks the definitions the PTO lane/metadata
 * classification needs. Symbolic analysis environments (bind classification,
 * serial loop variables, metadata lane use) are saved and restored per
 * statement scope so the two arms of an If start from their parent environment.
 * The first error terminates compilation with a `[VerifyParallelToPTO]`
 * diagnostic.
 *
 * Pure hand-written VMI regions without high-level operations and SIMT_VF
 * blocks are skipped entirely. Direct tile operations use the VF lanes
 * annotation independently of any neighboring Parallel unit.
 */

#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <functional>
#include <optional>
#include <set>
#include <sstream>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "../../transform/common/attr.h"
#include "buffer_version.h"
#include "op/builtin.h"
#include "parallel_to_pto_utils.h"
#include "vmi_alloc.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;
namespace pto_analysis = ::tvm::tl::pto;

namespace {

class VerifyParallelToPTOImpl : public StmtExprVisitor {
public:
  VerifyParallelToPTOImpl(const PrimFunc &f, bool relaxed_minmax,
                          bool force_let_inline)
      : values_(f), relaxed_minmax_(relaxed_minmax),
        force_let_inline_(force_let_inline) {}

  void Verify(const PrimFunc &f) {
    storage_.Build(f->body);
    storage_.ValidateUses(f->body);
    CollectVolatileAllocs(f->body);
    pto::CollectHandleBindTargets(f->body, &handle_bind_targets_);
    VisitStmt(f->body);
  }

private:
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
  // layer, a Parallel under While, and other unsupported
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
    RegionVisitor(VerifyParallelToPTOImpl *parent, bool has_parallel)
        : parent_(parent), has_parallel_(has_parallel) {}

    void VisitStmt_(const BindNode *op) final {
      if (!in_parallel_)
        binds_.Set(op->var, op->value);
      StmtExprVisitor::VisitStmt_(op);
    }

    bool overwrites_local = false;

    void VisitStmt_(const BufferStoreNode *op) final {
      CheckScope(op->buffer);
      const bool local = parent_->storage_.IsOrdinary(op->buffer);
      if (local && parent_->force_let_inline_) {
        // alloc_var starts at zero. An alloc_local has no value to snapshot
        // before its first assignment.
        overwrites_local |= op->buffer.scope() == "local.var" ||
                            !written_locals_.insert(op->buffer->data).second;
      }
      if (!in_parallel_ && local) {
        parent_->storage_.CheckSlot(op->buffer, op->indices, parent_->analyzer_,
                                    binds_);
        if (!op->value.dtype().is_scalar())
          parent_->Fail("memory access",
                        "expected scalar initialization of a Parallel local");
      }
      VisitAccessMetadata(op->buffer, op->indices, op->predicate);
      StmtExprVisitor::VisitStmt_(op);
    }
    void VisitExpr_(const BufferLoadNode *op) final {
      CheckScope(op->buffer);
      if (!in_parallel_ && parent_->storage_.IsOrdinary(op->buffer)) {
        parent_->storage_.CheckSlot(op->buffer, op->indices, parent_->analyzer_,
                                    binds_);
      }
      VisitAccessMetadata(op->buffer, op->indices, op->predicate);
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
      bool saved = in_parallel_;
      in_parallel_ |=
          op->kind == ForKind::kParallel && !pto::UsesExplicitSIMD(op->body);
      StmtExprVisitor::VisitStmt_(op);
      in_parallel_ = saved;
    }

  private:
    bool in_parallel_ = false;
    bool in_address_metadata_ = false;
    std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual> written_locals_;
    Map<Var, PrimExpr> binds_;

    void VisitAccessMetadata(const Buffer &buffer,
                             const Array<PrimExpr> &indices,
                             const Optional<PrimExpr> &predicate) {
      // The base visitor skips predicates and view metadata at use sites.
      // Loads in either must reach CheckScope just like ordinary index loads.
      if (predicate.defined())
        VisitExpr(predicate.value());
      const bool saved = in_address_metadata_;
      in_address_metadata_ = true;
      for (const PrimExpr &field : pto::PtoAddressMetadata(buffer, indices))
        VisitExpr(field);
      in_address_metadata_ = saved;
    }

    void CheckScope(const Buffer &buffer) {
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
      // Direct reduce/fill operands remain UB-only without Parallel. Their
      // view addresses can still read scalar locals and 64-bit indices.
      const bool allow_scalar = has_parallel_ || in_address_metadata_;
      if (scope != "shared" && scope != "shared.dyn" &&
          !(allow_scalar && parent_->storage_.IsOrdinary(buffer))) {
        std::ostringstream oss;
        oss << "buffer `" << buffer->name << "` has scope `" << scope
            << (allow_scalar
                    ? "`; expected UB or an ordinary local"
                    : "`; only UB (shared/shared.dyn) accesses are supported");
        parent_->Fail("memory access", oss.str());
      }
      if (buffer->dtype.is_bool() && parent_->storage_.IsOrdinary(buffer))
        return; // Mutable masks are rejected when checking promoted slots.
      if (!pto::IsSupportedElementDType(buffer->dtype) &&
          !(allow_scalar && pto::IsSupportedScalarDType(buffer->dtype))) {
        std::ostringstream oss;
        oss << "buffer `" << buffer->name << "` element dtype " << buffer->dtype
            << " is not supported by the unified element "
               "addressing (no sub-byte packed types, no "
               "pre-vectorized elements, no FP64, 8/16/32-bit widths only)";
        parent_->Fail("dtype", oss.str());
      }
    }
    VerifyParallelToPTOImpl *parent_;
    bool has_parallel_;
  };

  // ------------------------------------------------------------------
  // Run before the expression/statement whitelist: Legalize may add old-value
  // reads to conditional stores, or turn branches into Select. Classify the
  // original access at its execution position, without following a saved
  // load's Var back to its definition and changing that execution position.
  class ConditionalIndexedAccessVisitor : public StmtExprVisitor {
  public:
    ConditionalIndexedAccessVisitor(
        VerifyParallelToPTOImpl *parent, const Var &loop_var,
        const pto_analysis::PtoInverseMapping &mapping)
        : parent_(parent), loop_var_(loop_var), mapping_(mapping) {}

    void VisitStmt_(const IfThenElseNode *op) final {
      std::ostringstream condition;
      condition << op->condition;
      InContext("IfThenElse condition `" + condition.str() + "`",
                [&] { VisitExpr(op->condition); });
      auto visit_branch = [&](const Stmt &body, const char *branch) {
        Map<Var, PrimExpr> saved_env = bind_env_;
        InContext(std::string("IfThenElse ") + branch + " branch (condition `" +
                      condition.str() + "`)",
                  [&] { VisitStmt(body); });
        bind_env_ = std::move(saved_env);
      };
      visit_branch(op->then_case, "then");
      if (op->else_case.defined()) {
        visit_branch(op->else_case.value(), "else");
      }
    }

    void VisitExpr_(const SelectNode *op) final {
      InContext("Select condition", [&] { VisitExpr(op->condition); });
      InContext("Select true value", [&] { VisitExpr(op->true_value); });
      InContext("Select false value", [&] { VisitExpr(op->false_value); });
    }

    void VisitExpr_(const CallNode *op) final {
      Call call = GetRef<Call>(op);
      if (pto_analysis::GetPtoBitOp(call) != pto_analysis::PtoBitOp::kNone ||
          pto_analysis::GetPtoMaskLogicOp(call) ||
          op->op.same_as(builtin::bitwise_not()) ||
          pto_analysis::GetPtoUnaryOp(call)) {
        StmtExprVisitor::VisitExpr_(op);
      }
      // Unknown calls (including unsupported conditional intrinsics) keep
      // their existing whitelist diagnostic; do not infer their evaluation.
    }

    void VisitExpr_(const LetNode *) final {}

    void VisitStmt_(const BindNode *op) final {
      if (contexts_.empty()) {
        VisitExpr(op->value);
      } else {
        InContext("Bind `" + std::string(op->var->name_hint) + "` value",
                  [&] { VisitExpr(op->value); });
      }
      bind_env_.Set(op->var, op->value);
    }

    void VisitStmt_(const AttrStmtNode *op) final {
      Map<Var, PrimExpr> saved_env = bind_env_;
      if (auto node = op->node.try_cast<PrimExpr>()) {
        VisitExpr(node.value());
      }
      StmtExprVisitor::VisitStmt_(op);
      bind_env_ = std::move(saved_env);
    }

    void VisitStmt_(const ForNode *op) final {
      if (op->kind != ForKind::kSerial) {
        return;
      }
      VisitExpr(op->min);
      VisitExpr(op->extent);
      if (op->step.defined()) {
        VisitExpr(op->step.value());
      }
      Map<Var, PrimExpr> saved_env = bind_env_;
      mapping_.serial_loops.push_back(GetRef<For>(op));
      VisitStmt(op->body);
      mapping_.serial_loops.pop_back();
      bind_env_ = std::move(saved_env);
    }

    // These forms are rejected by the existing unit whitelist.
    void VisitStmt_(const WhileNode *) final {}
    void VisitStmt_(const SBlockNode *) final {}
    void VisitStmt_(const SBlockRealizeNode *) final {}
    void VisitStmt_(const AssertStmtNode *) final {}

    void VisitStmt_(const BufferStoreNode *op) final {
      VisitPredicatedAccess(op->predicate, "BufferStore", [&] {
        for (const auto &field :
             pto::PtoAddressMetadata(op->buffer, op->indices))
          VisitExpr(field);
        // Check the original store even when there is no old-value load.
        CheckAccess(op->buffer, op->indices, /*is_write=*/true);
        StmtExprVisitor::VisitStmt_(op);
      });
    }

    void VisitExpr_(const BufferLoadNode *op) final {
      VisitPredicatedAccess(op->predicate, "BufferLoad", [&] {
        // Nested index reads have their own access classification and may
        // require gather even when the enclosing payload access does not.
        StmtExprVisitor::VisitExpr_(op);
        for (const auto &field :
             pto::PtoAddressMetadata(op->buffer, op->indices))
          VisitExpr(field);
        CheckAccess(op->buffer, op->indices, /*is_write=*/false);
      });
    }

  private:
    void InContext(const std::string &context,
                   const std::function<void()> &visit) {
      contexts_.push_back(context);
      visit();
      contexts_.pop_back();
    }

    void VisitPredicatedAccess(const Optional<PrimExpr> &predicate,
                               const char *kind,
                               const std::function<void()> &visit) {
      if (!predicate.defined()) {
        visit();
        return;
      }
      // Leave unsupported predicates to VerifyAccess so the diagnostic names
      // the guarded buffer before any nested gather/scatter is considered.
      if (!is_one(analyzer_.Simplify(predicate.value()))) {
        return;
      }
      const std::string context = std::string(kind) + " access predicate";
      // Base TIR visitors skip the predicate field. Inspect its reads even
      // if simplifying it would erase them, then check the guarded access.
      InContext(context + " condition", [&] { VisitExpr(predicate.value()); });
      visit();
    }

    [[noreturn]] void FailAccess(const Buffer &buffer,
                                 const Array<PrimExpr> &indices, bool is_write,
                                 const std::string &reason) {
      std::ostringstream oss;
      oss << "buffer `" << buffer->name << "` " << (is_write ? "store" : "load")
          << " at " << BufferLoad(buffer, indices) << " " << reason << " in ";
      for (size_t i = 0; i < contexts_.size(); ++i) {
        if (i != 0)
          oss << " -> ";
        oss << contexts_[i];
      }
      oss << "; conditional gather/scatter is not yet supported";
      parent_->Fail("control flow", oss.str());
    }

    void CheckAccess(const Buffer &buffer, const Array<PrimExpr> &indices,
                     bool is_write) {
      if (contexts_.empty() ||
          !pto_analysis::IsOrdinaryUbScope(buffer.scope())) {
        return;
      }
      for (const PrimExpr &index : indices) {
        PostOrderVisit(index, [&](const ObjectRef &node) {
          if (const auto *var = node.as<VarNode>();
              var && var != loop_var_.get() &&
              var != mapping_.inner_var.get() &&
              var != mapping_.outer_var.get() &&
              !bind_env_.count(GetRef<Var>(var)) &&
              !mapping_.IsInnerSerialVar(var) &&
              !parent_->values_.Lookup(GetRef<Var>(var))) {
            FailAccess(buffer, indices, is_write,
                       "cannot be classified reliably: variable `" +
                           std::string(var->name_hint) +
                           "` is not defined in this lexical scope");
          }
        });
      }
      try {
        auto access = pto_analysis::AnalyzeBufferAccess(
            buffer, indices, is_write, loop_var_, mapping_, bind_env_);
        // The local branch-mask lowering supports predicated point writes.
        if (access.RequiresIndexedInstruction(mapping_.logical_extent == 1)) {
          FailAccess(buffer, indices, is_write,
                     pto_analysis::AccessPatternToString(access.pattern) +
                         " access requires " +
                         (is_write ? "scatter" : "gather"));
        }
      } catch (const pto_analysis::PtoAnalysisError &err) {
        FailAccess(buffer, indices, is_write,
                   std::string("cannot be classified reliably: ") + err.what());
      }
    }

    VerifyParallelToPTOImpl *parent_;
    Var loop_var_;
    pto_analysis::PtoInverseMapping mapping_;
    arith::Analyzer analyzer_;
    Map<Var, PrimExpr> bind_env_;
    std::vector<std::string> contexts_;
  };

  // ------------------------------------------------------------------
  // Unit-level checks
  // ------------------------------------------------------------------
  class UnitVisitor : public StmtExprVisitor {
  public:
    UnitVisitor(VerifyParallelToPTOImpl *parent, const Var &loop_var,
                const pto_analysis::PtoInverseMapping &mapping)
        : parent_(parent), loop_var_(loop_var), mapping_(mapping),
          analyzer_storage_(parent->analyzer_->Clone()),
          analyzer_(analyzer_storage_.get()), values_(parent->values_) {}

    void VisitStmt_(const AttrStmtNode *op) final {
      // Analyze the *whole* metadata expression with the shared
      // lane-use analysis — composite expressions (Add/Cast over loads)
      // classify correctly, bind identity is preserved, and unknown forms
      // produce a diagnostic instead of a crash. Containers are still
      // rejected.
      auto check_meta_expr = [&](const PrimExpr &meta) {
        parent_->RequireScalar(meta, "AttrStmt metadata", values_);
        std::string why;
        if (!pto::IsScalarMetadata(meta, Context(), &why)) {
          if (!why.empty())
            parent_->Fail("expression",
                          "AttrStmt metadata cannot be analyzed: " + why);
          parent_->Fail("expression",
                        "AttrStmt metadata depends on lane-varying values; "
                        "metadata cannot yet be given lane semantics");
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
      auto saved_values = values_;
      StmtExprVisitor::VisitStmt_(op);
      bind_env_ = std::move(saved_env);
      values_ = std::move(saved_values);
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
      const auto check_bound = [&](const PrimExpr &bound, const char *name) {
        parent_->RequireScalar(bound, std::string("T.serial shell ") + name,
                               values_, true);
      };
      check_bound(op->min, "lower bound");
      check_bound(op->extent, "extent");
      if (op->step)
        check_bound(op->step.value(), "step");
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
        const auto admit_bound = [&](const PrimExpr &bound, const char *which) {
          std::string why;
          if (pto::IsScalarMetadata(bound, Context(), &why)) {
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
      // Record the range as a fact for the lane/metadata analysis that runs
      // inside the shell body.
      pto::ScopedPtoLoopBounds bounds(analyzer_, GetRef<For>(op));
      Map<Var, PrimExpr> saved_env = bind_env_;
      auto saved_values = values_;
      values_.Define(op->loop_var);
      mapping_.serial_loops.push_back(GetRef<For>(op));
      StmtExprVisitor::VisitStmt_(op);
      mapping_.serial_loops.pop_back();
      bind_env_ = std::move(saved_env);
      values_ = std::move(saved_values);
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
      auto condition = CheckComputeValue(op->condition, "if condition");
      VisitExpr(op->condition);
      const bool parent = masked_;
      masked_ = parent || !condition.IsScalar();
      VisitArmScoped(op->then_case);
      if (op->else_case.defined()) {
        VisitArmScoped(op->else_case.value());
      }
      masked_ = parent;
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
      if (parent_->storage_.IsPromoted(op->buffer->data))
        return;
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
      auto info = CheckComputeValue(op->value,
                                    "bind `" + op->var->name_hint + "` value");
      bind_env_.Set(op->var, op->value);
      values_.Define(op->var, info.kind);
      StmtExprVisitor::VisitStmt_(op);
    }
    void VisitStmt_(const EvaluateNode *op) final {
      // An Evaluate value is a compute value — same admission as a Bind RHS
      // and a store value.
      CheckComputeValue(op->value, "evaluate value");
      StmtExprVisitor::VisitStmt_(op);
    }
    void VisitStmt_(const BufferStoreNode *op) final {
      auto info = CheckComputeValue(op->value, "store value");
      pto::CheckBroadcastValue(info, "Parallel store");
      VerifyAccess(
          op->buffer, op->indices, /*is_write=*/true, op->predicate,
          info.CanUsePointStore(op->value, mapping_.logical_extent, masked_));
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
    pto::ValueContext Context() {
      return {values_,           loop_var_, mapping_,
              analyzer_,         bind_env_, parent_->relaxed_minmax_,
              &parent_->storage_};
    }

    // Visit one If arm from the parent analysis environment. The definitions
    // of one arm are scoped to that arm: a Bind registered inside cannot make
    // the sibling arm or a later sibling statement classify differently. Serial
    // loop variables register/erase themselves, so no extra loop state is
    // saved here.
    void VisitArmScoped(const Stmt &arm) {
      Map<Var, PrimExpr> saved_env = bind_env_;
      auto saved_values = values_;
      StmtExprVisitor::VisitStmt(arm);
      bind_env_ = std::move(saved_env);
      values_ = std::move(saved_values);
    }

    // Float computations inside an address use the same scalar/vector rules
    // as store values and Bind RHSs. Stop at loads: their indices and physical
    // view metadata are checked when the unit visitor reaches that load.
    void CheckAddressValues(const PrimExpr &address, bool scalar_address,
                            const std::string &what) {
      std::vector<PrimExpr> pending{address};
      std::set<const VarNode *> visited;
      const auto context = Context();
      while (!pending.empty()) {
        PrimExpr expr = pending.back();
        pending.pop_back();
        PreOrderVisit(expr, [&](const ObjectRef &node) {
          if (node.as<BufferLoadNode>())
            return false;
          // Check each saved integer coordinate once, like an inline index.
          if (auto var = node.as<Var>();
              var && pto::IsPtoIndexDType((*var).dtype())) {
            if (auto rhs = bind_env_.Get(*var)) {
              if (visited.insert(var->get()).second)
                pending.push_back(*rhs);
              return false;
            }
          }
          if (auto value = node.as<PrimExpr>()) {
            const auto *cast = value->as<CastNode>();
            if (pto::IsFloatFamily(value->dtype()) ||
                (cast && pto::IsFloatFamily(cast->value.dtype()))) {
              auto info = CheckComputeValue(*value, "address value");
              // AnalyzePtoAddress checks float-to-index casts against the
              // complete offset, where a zero stride can cancel an index.
              if (scalar_address && info.IsPoint() &&
                  !pto::IsPtoFloatToIndex(*value))
                parent_->RejectNonScalar(*value, what);
              return false;
            }
            parent_->CheckScalarValue(*value, what, values_, /*shell=*/false,
                                      &context, /*index_operand=*/true);
          }
          return true;
        });
      }
    }

    void CheckAddress(const Buffer &buffer, const Array<PrimExpr> &indices,
                      const std::string &what, bool scalar_address = true) {
      const auto context = Context();
      const auto *index_context = mapping_.logical_extent ? &context : nullptr;
      auto check_private_index = [&](const BufferLoadNode *load) {
        // A shared one-lane value can be broadcast into vector offsets.
        if (!scalar_address &&
            mapping_.vmi_registers.Get(load->buffer->data).value_or(0) == 1)
          return;
        if (parent_->storage_.IsPromoted(load->buffer->data) &&
            !mapping_.private_indices.count(load->buffer->data.get()))
          parent_->Fail("expression",
                        what +
                            " requires a scalar, got a lane-private value: " +
                            load->buffer->name);
      };
      auto check = [&](const PrimExpr &expr, bool metadata) {
        if (index_context && !pto::IsSupportedAddressExpr(expr, mapping_))
          parent_->Fail("memory access",
                        "buffer `" + buffer->name +
                            "`: complete indexed offset contains an "
                            "unsupported call or index load");
        const bool unit_index = index_context && !metadata;
        if (unit_index)
          CheckAddressValues(expr, scalar_address, what);
        else
          parent_->RequireScalar(expr, what, values_, false, index_context);
        PostOrderVisit(expr, [&](const ObjectRef &n) {
          if (const auto *load = n.as<BufferLoadNode>()) {
            VerifyAccessPredicate(load->buffer, load->predicate);
            check_private_index(load);
          }
          if (const auto *call = n.as<CallNode>();
              call && call->op.same_as(builtin::if_then_else())) {
            // Only the offset may be lazy. Its predicate and both arms
            // must be scalar, even if the rest of the index uses a lane.
            std::string why;
            if (!pto::IsScalarMetadata(GetRef<PrimExpr>(call), context, &why))
              parent_->Fail(
                  "expression",
                  what + " requires a lane-uniform scalar if_then_else offset" +
                      (why.empty() ? "" : ": " + why));
          }
          if (const auto *select = n.as<SelectNode>())
            CheckComputeValue(select->condition, "address Select condition");
          if (auto var = n.as<Var>()) {
            if (auto rhs = bind_env_.Get(*var)) {
              // CheckAddressValues follows integer Binds and checks floating
              // operands as part of the expression that consumes them.
              if (!unit_index)
                parent_->RequireScalar(*rhs, what, values_, false,
                                       index_context);
              PostOrderVisit(*rhs, [&](const ObjectRef &source) {
                if (const auto *load = source.as<BufferLoadNode>())
                  check_private_index(load);
              });
            }
            if (var->get() != loop_var_.get() &&
                var->get() != mapping_.serial_var() && !values_.Lookup(*var))
              parent_->Fail("expression",
                            "variable `" + (*var)->name_hint +
                                "` is used but never defined in this kernel");
          }
        });
      };
      try {
        for (const auto &index : indices)
          check(index, /*metadata=*/false);
        for (const auto &field : pto::PtoAddressMetadata(buffer, indices)) {
          check(field, /*metadata=*/true);
          PostOrderVisit(field, [&](const ObjectRef &node) {
            if (const auto *load = node.as<BufferLoadNode>())
              VerifyAccess(load->buffer, load->indices, false, load->predicate);
          });
        }
      } catch (const pto::PtoAnalysisError &err) {
        parent_->Fail("expression", what + ": " + err.what());
      }
    }

  public:
    // Addresses have separate scalar and predicate constraints. The shared
    // planner checks every computation node, stopping at the load itself.
    pto::ValueInfo CheckComputeValue(const PrimExpr &value,
                                     const std::string &what) {
      // Within a Parallel unit, VerifyAccess first classifies each address.
      // Region-level loads always require a scalar address.
      if (!mapping_.logical_extent) {
        PostOrderVisit(value, [&](const ObjectRef &node) {
          if (const auto *load = node.as<BufferLoadNode>()) {
            if (pto::IsSupportedFloat8(load->dtype) ||
                parent_->storage_.IsOrdinary(load->buffer))
              VerifyAccessPredicate(load->buffer, load->predicate);
            CheckAddress(load->buffer, load->indices,
                         "region-level buffer address");
          }
        });
      }
      try {
        return pto::AnalyzeValue(value, Context()).result;
      } catch (const pto::ValueError &err) {
        parent_->Fail(err.category,
                      std::string_view(err.category) == "expression"
                          ? what + ": " + err.what()
                          : err.what());
      } catch (const pto::PtoAnalysisError &err) {
        parent_->Fail("expression",
                      what + " cannot be classified: " + err.what());
      }
    }

  private:
    void VerifyAccessPredicate(const Buffer &buffer,
                               const Optional<PrimExpr> &predicate) {
      parent_->CheckPredicate(buffer, predicate, values_, loop_var_.get(),
                              mapping_.serial_var());
    }

    void VerifyAccess(const Buffer &buffer, const Array<PrimExpr> &indices,
                      bool is_write, const Optional<PrimExpr> &predicate,
                      bool point_store = false) {
      VerifyAccessPredicate(buffer, predicate);
      const char *what = is_write ? "store address" : "load address";
      if (parent_->storage_.IsOrdinary(buffer)) {
        CheckAddress(buffer, indices, what);
        parent_->storage_.CheckSlot(buffer, indices, analyzer_, bind_env_);
        if (is_write && !parent_->storage_.IsPromoted(buffer->data))
          parent_->Fail(
              "memory access",
              "external ordinary storage write outside the owning SIMD_VF: " +
                  buffer->name);
        return;
      }
      try {
        auto access = pto_analysis::AnalyzeBufferAccess(
            buffer, indices, is_write, loop_var_, mapping_, bind_env_);
        CheckAddress(buffer, indices, what,
                     access.pattern != pto::AccessPattern::kIndexed);
        if (buffer->dtype.is_bool() &&
            (is_write || access.pattern != pto::AccessPattern::kLaneUniform))
          parent_->RejectBoolAccess(buffer, is_write);
        if ((is_write || access.pattern != pto::AccessPattern::kLaneUniform) &&
            !pto::IsSupportedElementDType(buffer->dtype)) {
          std::ostringstream reason;
          reason << "buffer `" << buffer->name << "` element dtype "
                 << buffer->dtype << " is not supported for vector "
                 << (is_write ? "stores" : "loads");
          if (!is_write)
            reason << " (unsupported dtype in a loaded index expression)";
          parent_->Fail("dtype", reason.str());
        }
        if (access.RequiresIndexedInstruction(point_store)) {
          Buffer allocation = pto::FindAllocationOwner(
              parent_->active_allocations_, buffer, "VerifyParallelToPTO");
          auto owner = pto::CheckIndexedMemoryOwner(
              buffer, allocation, analyzer_, "VerifyParallelToPTO");
          auto plan = pto::PlanPtoIndexedAccess(
              access, owner, loop_var_, mapping_, analyzer_,
              parent_->buffer_versions_, bind_env_);
          if (plan.version_index)
            parent_->RequireScalar(*plan.version_index, "indexed version",
                                   values_);
        }
      } catch (const pto_analysis::PtoAnalysisError &err) {
        parent_->Fail("memory access", err.what());
      }
    }

    VerifyParallelToPTOImpl *parent_;
    const Var &loop_var_;
    pto_analysis::PtoInverseMapping mapping_;
    std::unique_ptr<arith::Analyzer> analyzer_storage_;
    arith::Analyzer *analyzer_;
    Map<Var, PrimExpr> bind_env_;
    pto::ValueScope values_;
    bool masked_ = parent_->masked_;
  };

  // ------------------------------------------------------------------
  // Keep definitions local to the enclosing statement. Flat definitions
  // survive until their sequence ends, never across sibling branches.
  void VisitStmt(const Stmt &stmt) final {
    auto saved = values_;
    const size_t allocation_mark = active_allocations_.size();
    bool flat = values_.Enter(stmt);
    if (const auto *bind = stmt.as<BindNode>())
      values_.Define(bind->var);
    StmtExprVisitor::VisitStmt(stmt);
    if (!flat) {
      active_allocations_.resize(allocation_mark);
      values_ = std::move(saved);
    }
  }

  void VisitStmt_(const AllocBufferNode *op) final {
    active_allocations_.push_back(op->buffer);
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const IfThenElseNode *op) final {
    auto saved = values_;
    VisitStmt(op->then_case);
    values_ = std::move(saved);
    if (op->else_case.defined())
      VisitStmt(op->else_case.value());
  }

  void VisitStmt_(const ForNode *op) final {
    std::optional<pto::ScopedPtoLoopBounds> bounds;
    if (op->kind == ForKind::kSerial || op->kind == ForKind::kThreadBinding)
      bounds.emplace(analyzer_, GetRef<For>(op));
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == tl::attr::kBufferVersion) {
      auto saved = buffer_versions_;
      for (const auto &[storage, count] : op->node.cast<BufferVersionMap>()) {
        buffer_versions_.Set(storage, count);
      }
      StmtExprVisitor::VisitStmt_(op);
      buffer_versions_ = std::move(saved);
      return;
    }
    if (op->attr_key == tirx::attr::thread_extent) {
      if (const auto *iv = op->node.as<IterVarNode>()) {
        auto launch = analyzer_->Clone();
        launch->Bind(iv->var, Range::FromMinExtent(make_zero(iv->var.dtype()),
                                                   op->value));
        auto *previous = analyzer_;
        analyzer_ = launch.get();
        StmtExprVisitor::VisitStmt_(op);
        analyzer_ = previous;
        return;
      }
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const SBlockNode *op) final {
    for (const auto &buffer : op->alloc_buffers)
      active_allocations_.push_back(buffer);
    if (auto versions = op->annotations.Get(kManualMultiBuffer))
      for (const auto &[buffer, count] :
           versions.value().cast<BufferVersionMap>())
        buffer_versions_.Set(buffer, count);
    if (op->name_hint != "SIMD_VF")
      return StmtExprVisitor::VisitStmt_(op);
    // Shared region scan: same implementation as Vectorize.
    const Stmt &region = op->body;
    pto_analysis::PtoRegionScan scan = pto_analysis::ScanPtoRegion(region);
    if (!scan.NeedsConversion()) {
      // Leave scalar and hand-written VMI regions on their original path.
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
    if (scan.has_tile_op_in_expression) {
      Fail("tileop position", "direct reduce and fill/clear must appear as a "
                              "direct Evaluate(Call) statement");
    }
    const std::vector<For> &units = scan.units;

    // Only now is the lanes annotation required.
    int64_t lanes = ReadLanes(op);
    current_lanes_ = lanes;
    SetRegionContext(); // refresh the region context with the lane count

    if (scan.has_any_parallel && scan.has_simd_op)
      Fail("mixing", "hand-written tl.simd.* calls cannot be mixed with "
                     "T.Parallel inside a converting SIMD_VF block");
    if (scan.has_vmi_op) {
      const char *operation =
          scan.has_any_parallel ? "T.Parallel" : "direct reduce";
      Fail("mixing",
           std::string("hand-written tl.vmi.* calls cannot be mixed with ") +
               operation + " inside a converting SIMD_VF block");
    }
    try {
      local_registers_ = pto::InferPtoLocalRegisters(
          storage_, GetRef<SBlock>(op), values_, lanes);
    } catch (const pto::PtoAnalysisError &error) {
      Fail("expression", error.what());
    }
    for (const Buffer &buffer : storage_.Allocations(op)) {
      if (!storage_.IsPromoted(buffer->data))
        continue;
      storage_.CheckSlot(buffer, {Integer(0)}, analyzer_);
      if (buffer->dtype.is_bool())
        Fail("dtype",
             "mutable local cannot store Mask1 or MaskVL: " + buffer->name);
      if (buffer.scope() == "local.var")
        pto::CheckBroadcastDType(buffer->dtype,
                                 "default zero initialization of " +
                                     std::string(buffer->name));
      auto width = storage_.Kind(buffer->data) == pto::ValueKind::kOneLaneVmi
                       ? 1
                       : lanes;
      Buffer promoted =
          decl_buffer(buffer->shape, buffer->dtype.with_lanes(width),
                      buffer->name, "local.var");
      vmi::ValidateDataSlot(promoted.get(), "PTO Parallel private allocation");
    }

    // Region-level checks across the whole converting region.
    RegionVisitor region_visitor(this, scan.has_any_parallel);
    region_visitor(region);

    // Per-unit checks in order (multiple sequential units OK) against the
    // lexical definition snapshot at each unit's position.
    masked_ = false;
    size_t next_unit = 0;
    WalkRegion(region, units, lanes, &next_unit);
    // LetInline runs before PTO lowering. A saved local read cannot be
    // recovered once it has been inlined past an overwrite.
    if (force_let_inline_ && scan.has_any_parallel &&
        region_visitor.overwrites_local)
      Fail("configuration",
           "tl.force_let_inline cannot preserve saved reads of mutable "
           "PTO Parallel locals. Use the default tl.force_let_inline=False");
    ICHECK(next_unit == units.size())
        << "[VerifyParallelToPTO] internal error: region walk and unit "
           "scan disagree on the unit count";
  }

  // ------------------------------------------------------------------
  // Per-unit checks (structure, ranges, layout)
  // ------------------------------------------------------------------
  void VerifyUnit(const For &unit, int64_t lanes, size_t unit_index) {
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
      }
    }();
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
    pto::SetPtoIndexStorage(&mapping, unit, local_registers_);
    values_.AddVmiRegisters(&mapping);
    ConditionalIndexedAccessVisitor conditional_accesses(this, vector_var,
                                                         mapping);
    conditional_accesses(body_to_verify);
    UnitVisitor unit_visitor(this, vector_var, mapping);
    unit_visitor(body_to_verify);
  }

  void CheckPredicate(const Buffer &buffer, const Optional<PrimExpr> &predicate,
                      const pto::ValueScope &values,
                      const VarNode *axis = nullptr,
                      const VarNode *serial = nullptr) {
    if (predicate.defined()) {
      // Check references before simplification can erase them. Use only
      // the expression itself, without Bind substitution or loop ranges.
      PostOrderVisit(predicate.value(), [&](const ObjectRef &node) {
        const auto *v = node.as<VarNode>();
        if (v == nullptr || v == axis || v == serial ||
            values.Lookup(GetRef<Var>(v))) {
          return;
        }
        Fail("expression", "variable `" + v->name_hint +
                               "` is used but never defined in this kernel");
      });
      arith::Analyzer probe;
      if (!is_one(probe.Simplify(predicate.value()))) {
        Fail("memory access",
             "buffer `" + buffer->name +
                 "` carries an access predicate that is not provably true "
                 "(non-trivial access predicate); predicated load/store is "
                 "not yet supported");
      }
    }
  }

  // A one-element register has a scalar TIR dtype, but cannot feed a scalar
  // instruction. Check the complete expression, including aliases and casts.
  void RequireScalar(const PrimExpr &expr, const std::string &what,
                     const pto::ValueScope &values, bool shell = false,
                     const pto::ValueContext *index_context = nullptr) {
    PostOrderVisit(expr, [&](const ObjectRef &node) {
      // The visitor checks the subscript expressions. A load
      // in a condition, loop bound or another view can hide further casts
      // in its own address metadata.
      if (const auto *load = node.as<BufferLoadNode>()) {
        if (storage_.IsOrdinary(load->buffer))
          CheckPredicate(load->buffer, load->predicate, values);
        if (storage_.IsPromoted(load->buffer->data) &&
            (!index_context ||
             storage_.Kind(load->buffer->data) == pto::ValueKind::kOneLaneVmi))
          Fail("expression", what + " requires a scalar, got " +
                                 (storage_.Kind(load->buffer->data) ==
                                          pto::ValueKind::kOneLaneVmi
                                      ? "OneLaneVmi: "
                                      : "a lane-private value (VectorVmi): ") +
                                 load->buffer->name);
        if (pto::IsSupportedFloat8(load->dtype))
          Fail("expression",
               what + " requires a scalar, got a one-lane FP8 register");
        for (const auto &field :
             pto::PtoAddressMetadata(load->buffer, load->indices))
          RequireScalar(field, "region-level buffer address", values, shell,
                        index_context);
        return;
      }
      if (auto value = node.as<PrimExpr>())
        CheckScalarValue(*value, what, values, shell, index_context);
    });
  }

  void CheckScalarValue(const PrimExpr &value, const std::string &what,
                        const pto::ValueScope &values, bool shell,
                        const pto::ValueContext *index_context,
                        bool index_operand = false) {
    if (const auto *v = value.as<VarNode>()) {
      auto info = values.Lookup(GetRef<Var>(v));
      if (!info || info->IsScalar())
        return;
      if (index_operand && info->IsPoint() && pto::IsPtoIndexDType(info->dtype))
        return;
      if (info->kind == pto::ValueKind::kVectorVmi) {
        // Coordinate aliases inside a unit are expanded by the address
        // analyzer. Outer vector bindings are never scalar offsets.
        if (values_.Lookup(GetRef<Var>(v)))
          Fail("expression",
               what + " requires a scalar, got VectorVmi: " + v->name_hint);
        if (!shell)
          return;
      }
    } else if (const auto *cast = value.as<CastNode>()) {
      if (const auto *load = cast->value.as<BufferLoadNode>();
          load && load->predicate.defined())
        return; // Preserve the existing predicate diagnostic in codegen.
      if (!pto::IsPointCast(cast) &&
          !pto::IsSupportedFloat8(cast->value.dtype())) {
        // Plain address arithmetic may include compiler-generated int64
        // casts outside the compute type matrix. Validate explicit options
        // and Boolean semantics without restricting these conversions.
        if (!cast->annotations.empty() || cast->dtype.is_bool()) {
          try {
            pto::CheckValueCast(cast, {pto::CastValueKind::kScalar, 1});
          } catch (const pto::ValueError &err) {
            Fail(err.category, err.what());
          }
        }
        return;
      }
    } else {
      const bool needs_point = pto::RequiresPointValue(value);
      const auto *call = value.as<CallNode>();
      // A mask guards the eventual store, never evaluation of its address
      // or loop bounds. A scalar result type proves nothing about effects.
      if (call && !pto::IsSupportedScalarCall(call) && !needs_point &&
          !(index_context &&
            pto::IsSupportedAddressExpr(value, index_context->mapping))) {
        const auto *op = call->op.as<OpNode>();
        const std::string name = op ? std::string(op->name) : "indirect call";
        if (name != "tl.infinity" && name != "tir.infinity")
          Fail(shell ? "loop structure" : "expression",
               what + " requires a supported lane-uniform scalar call, got `" +
                   name + "`");
      }
      if (!needs_point ||
          (index_context && (value.dtype().is_bool() ||
                             pto::InferValueKind(value, *index_context) ==
                                 pto::ValueKind::kVectorVmi)))
        return;
    }
    RejectNonScalar(value, what, shell);
  }

  [[noreturn]] void RejectNonScalar(const PrimExpr &source,
                                    const std::string &what,
                                    bool shell = false) {
    const std::string reason =
        shell ? ": shell bounds must not reference vector values"
              : " requires a scalar";
    std::ostringstream msg;
    msg << what << reason << ". `" << source << "` is "
        << (source.dtype().is_bool() ? "Mask1" : "a VMI value (OneLaneVmi)")
        << ". Store it to UB and reload it as a scalar of the same type";
    Fail(shell ? "loop structure" : "expression", msg.str());
  }

  void CheckRegionAddress(const Buffer &buffer,
                          const Array<PrimExpr> &indices) {
    for (const auto &index : indices)
      RequireScalar(index, "region-level buffer address", values_);
    for (const auto &field : pto::PtoAddressMetadata(buffer, indices))
      RequireScalar(field, "region-level buffer address", values_);
  }

  // Outside a parallel unit all ordinary loads have a single address.
  // Reuse the exact same expression admission, conversion and operand checks.
  pto::ValueInfo CheckRegionValue(const PrimExpr &expr) {
    // No Parallel axis here. The empty mapping (logical_extent == 0)
    // makes a UB read a single address, independent of any previous unit.
    pto::PtoInverseMapping mapping;
    mapping.lanes = current_lanes_;
    if (pto::IsExplicitSIMDCall(expr)) {
      if (masked_)
        Fail("expression",
             "explicit SIMD cannot execute under a dynamic Mask1");
      return {expr.dtype()};
    }
    Var no_axis;
    UnitVisitor check(this, no_axis, mapping);
    return check.CheckComputeValue(expr, "region expression");
  }

  void RejectBoolAccess(const Buffer &buffer, bool write) {
    Fail("memory access", std::string("bool UB ") + (write ? "write" : "read") +
                              " of " + std::string(buffer->name) +
                              " requires a single scalar address and value "
                              "outside masked writes. "
                              "Use T.bind for a predicate or store 0/1 in an "
                              "int32 UB and compare with zero");
  }

  // Keep Bind provenance in the same lexical scope as its definition.
  void WalkRegion(const Stmt &stmt, const std::vector<For> &units,
                  int64_t lanes, size_t *next_unit) {
    auto saved = values_;
    bool flat = values_.Enter(stmt);
    const size_t allocation_mark = active_allocations_.size();
    WalkRegionStmt(stmt, units, lanes, next_unit);
    if (!flat) {
      active_allocations_.resize(allocation_mark);
      values_ = std::move(saved);
    }
  }

  void WalkRegionStmt(const Stmt &stmt, const std::vector<For> &units,
                      int64_t lanes, size_t *next_unit) {
    if (const auto *for_node = stmt.as<ForNode>()) {
      if (for_node->kind == ForKind::kParallel) {
        ICHECK(*next_unit < units.size() && units[*next_unit].get() == for_node)
            << "[VerifyParallelToPTO] internal error: region walk and "
               "unit scan disagree on unit order";
        VerifyUnit(units[*next_unit], lanes, *next_unit);
        ++*next_unit;
        return;
      }
      RequireScalar(for_node->min, "serial loop min", values_);
      RequireScalar(for_node->extent, "serial loop extent", values_);
      if (for_node->step)
        RequireScalar(for_node->step.value(), "serial loop step", values_);
      pto::ScopedPtoLoopBounds bounds(analyzer_, GetRef<For>(for_node));
      WalkRegion(for_node->body, units, lanes, next_unit);
      return;
    }
    if (const auto *assertion = stmt.as<AssertStmtNode>()) {
      if (masked_)
        Fail("loop structure", "assert cannot execute under a dynamic Mask1");
      RequireScalar(assertion->condition, "region-level assert condition",
                    values_);
      return;
    }
    if (const auto *seq = stmt.as<SeqStmtNode>()) {
      for (const auto &s : seq->seq) {
        WalkRegion(s, units, lanes, next_unit);
      }
      return;
    }
    if (const auto *attr = stmt.as<AttrStmtNode>()) {
      if (auto expr = attr->node.try_cast<PrimExpr>())
        RequireScalar(expr.value(), "region-level AttrStmt metadata", values_);
      RequireScalar(attr->value, "region-level AttrStmt metadata", values_);
      WalkRegion(attr->body, units, lanes, next_unit);
      return;
    }
    if (const auto *alloc = stmt.as<AllocBufferNode>()) {
      active_allocations_.push_back(alloc->buffer);
      return;
    }
    if (const auto *block = stmt.as<SBlockNode>()) {
      for (const auto &buffer : block->alloc_buffers)
        active_allocations_.push_back(buffer);
      WalkRegion(block->body, units, lanes, next_unit);
      return;
    }
    if (const auto *realize = stmt.as<SBlockRealizeNode>()) {
      WalkRegion(realize->block, units, lanes, next_unit);
      return;
    }
    if (const auto *bind = stmt.as<BindNode>()) {
      auto info = CheckRegionValue(bind->value);
      values_.Define(bind->var, info.kind);
      return;
    }
    if (const auto *store = stmt.as<BufferStoreNode>()) {
      if (storage_.IsOrdinary(store->buffer))
        CheckPredicate(store->buffer, store->predicate, values_);
      CheckRegionAddress(store->buffer, store->indices);
      auto use = CheckRegionValue(store->value);
      if (storage_.IsOrdinary(store->buffer)) {
        if (storage_.IsPromoted(store->buffer->data)) {
          pto::CheckBroadcastValue(use, "Parallel local initialization");
        } else {
          ICHECK(!masked_ && use.IsScalar())
              << "PTO Parallel storage inference missed a promoted write: "
              << store->buffer->name;
        }
        return;
      }
      if (use.kind == pto::ValueKind::kVectorVmi)
        Fail("memory access",
             "single-element UB write cannot consume VectorVmi: " +
                 store->buffer->name);
      if (masked_ || use.IsPoint()) {
        if (store->buffer->dtype.is_bool())
          RejectBoolAccess(store->buffer, true);
        if (!pto::IsSupportedElementDType(store->buffer->dtype))
          Fail("dtype", "a masked or one-lane write requires a supported UB "
                        "element type");
        if (masked_ && pto::IsSupportedFloat8(store->buffer->dtype) &&
            use.IsScalar())
          Fail("dtype", "masked FP8 write requires a VMI value");
        if (store->predicate.defined())
          Fail("memory access", "predicated one-lane stores are unsupported");
      }
      return;
    }
    if (const auto *eval = stmt.as<EvaluateNode>()) {
      if (const auto *call_node = eval->value.as<CallNode>()) {
        auto call = GetRef<Call>(call_node);
        if (pto_analysis::IsPtoDirectReduce(call)) {
          SetRegionContext();
          try {
            for (const BufferRegion &region :
                 pto_analysis::CheckPtoDirectReduce(call, analyzer_,
                                                    buffer_versions_)) {
              CheckRegionAddress(region->buffer,
                                 region->region.Map([](const Range &range) {
                                   return range->min;
                                 }));
            }
          } catch (const pto_analysis::PtoAnalysisError &error) {
            Fail("reduce", error.what());
          }
          return;
        }
        if (pto_analysis::IsPtoFill(call)) {
          SetRegionContext();
          PrimExpr value;
          try {
            value =
                pto_analysis::CheckPtoFill(call, analyzer_, buffer_versions_);
          } catch (const pto_analysis::PtoAnalysisError &error) {
            Fail("fill/clear", error.what());
          }
          if (CheckRegionValue(value).kind == pto::ValueKind::kVectorVmi)
            Fail("fill/clear", "fill value must be uniform, got VectorVmi");
          return;
        }
      }
      CheckRegionValue(eval->value);
      return;
    }
    if (const auto *ite = stmt.as<IfThenElseNode>()) {
      const bool parent = masked_;
      auto condition = CheckRegionValue(ite->condition);
      if (condition.kind == pto::ValueKind::kVectorVmi)
        Fail("expression",
             "region-level if requires Scalar Bool or Mask1, got MaskVL");
      masked_ = parent || condition.IsPoint();
      auto saved = values_;
      WalkRegion(ite->then_case, units, lanes, next_unit);
      values_ = std::move(saved);
      if (ite->else_case.defined())
        WalkRegion(ite->else_case.value(), units, lanes, next_unit);
      masked_ = parent;
      return;
    }
    if (const auto *while_node = stmt.as<WhileNode>()) {
      if (masked_)
        Fail("loop structure",
             "while cannot execute under an outer dynamic Mask1");
      auto condition = CheckRegionValue(while_node->condition);
      if (!condition.IsScalar())
        Fail("expression",
             "region-level While condition requires a scalar "
             "(Scalar Bool), got " +
                 std::string(condition.IsPoint() ? "Mask1" : "MaskVL") +
                 ". Store numeric data to UB and reload it as a scalar of the "
                 "same type");
      WalkRegion(while_node->body, units, lanes, next_unit);
      return;
    }
  }

  arith::Analyzer analyzer_storage_;
  arith::Analyzer *analyzer_ = &analyzer_storage_;
  pto::ParallelStorageQuery storage_;
  Map<Var, int64_t> local_registers_;
  pto::ValueScope values_;
  bool relaxed_minmax_;
  bool force_let_inline_;
  bool masked_ = false;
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
  BufferVersionMap buffer_versions_;
  std::vector<Buffer> active_allocations_;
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
    VerifyParallelToPTOImpl verifier(
        f, ctx->GetConfig<Bool>("tl.pto.relaxed_minmax", Bool(true)).value(),
        ctx->GetConfig<Bool>(kForceLetInline, Bool(false)).value());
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
