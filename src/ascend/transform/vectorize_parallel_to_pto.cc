// Copyright (c) Tile-AI Corporation.
// Licensed under the MIT License.

/*!
 * \file vectorize_parallel_to_pto.cc
 * \brief VectorizeParallelToPTO: rewrite verified T.Parallel loops inside
 * PTO SIMD_VF blocks into logical VMI code.
 *
 * Consumes the pto_parallel_loop_layout fragment written by
 * LayoutInference and verified by VerifyParallelToPTO. Per parallel unit:
 *   1. invert the lane fragment through the shared helper (the inverse
 *      layout's own Forward result is the single source of truth);
 *   2. build the chunk loop for q in [0, ceil(E/L)), mapping the loop variable
 *      to q * L + lane;
 *   3. classify every access via the shared MemoryAccess analysis
 *      (continuous -> vload/vstore via tl.access_ptr(start, active_lanes, rw);
 *      lane-uniform -> scalar BufferLoad with lane bound to 0, or
 *      vload(size=1) for FP8 and single-element VMI consumers);
 *   4. convert the structured source statements recursively: If becomes
 *      either a scalar IfThenElse (scalar condition) or a pair of branch
 *      masks derived from the current active mask, and Serial is copied
 *      through as a scalar shell with only its body converted;
 *   5. emit the shared value plan, including one-lane promotions;
 *      every VMI with a return value is bound through EmitBind before use;
 *   6. delete the consumed layout annotation, keep the SIMD_VF block
 *      annotations, and leave no unconverted Parallel behind.
 *
 * Mask model. The converter tracks SSA references to runtime VMI masks; no
 * runtime mask stack is emitted. The unit's chunk/tail root mask is
 * mask_var_ (`shared_mask_` when the extent is divisible, a per-chunk
 * create_mask(remaining) otherwise). Every statement region has an active
 * mask (`active_mask_`), initialized to the root mask and narrowed at each
 * mask-valued conditional, including a runtime float comparison:
 *
 *     M_then = active & cond
 *     M_else = active & ~M_then            (only when an else arm exists)
 *
 * Continuous stores use the active mask, so an inactive lane is never
 * written. Branches do not modify the root mask, the layout or the chunk
 * mapping; `active_mask_`, `bind_env_` and `value_map_` are saved and
 * restored per If arm and per Serial shell. The source condition is
 * converted at the original If entry, so its loads are read once and before
 * any branch store (the entry snapshot). Min/Max use direct instructions or,
 * for strict floating point, ordered comparison and selection over the same
 * operands. `tl.infinity` becomes a FloatImm at the Call entry.
 *
 * Supported shapes: 1D parallel units and two-layer adjacent Parallel nests
 * (2D — the nest converts as one unit with the layout
 * annotation on its outermost For); sequential units and static extents
 * with full or tail masks are allowed. Nested If/Serial inside T.Parallel is
 * supported. A third parallel layer or any other unsupported structure is
 * rejected by Verify.
 *
 * A point float load reads only one element. A point result can use an
 * unmasked point store unless a surrounding lane mask guards the write.
 * Other non-divisible extents emit a tail chunk whose vload reads the full L
 * lanes from its chunk base: the ISA intentionally keeps load instructions
 * unmasked for performance, so the per-chunk tail mask constrains
 * computation and stores only, never the load. Reading the full L lanes
 * past the logical tail requires a caller-provided readable padded range.
 * A branch mask also leaves the load width unchanged. The caller must
 * provide L readable elements from the emitted start address, including
 * lanes excluded by the branch condition.
 * The compute and store masks keep those padded values out of the valid
 * outputs. Compact outputs of exactly E elements remain safe because the
 * masked store never writes past E.
 */

#include <tvm/ffi/base_details.h>
#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ffi/extra/structural_hash.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "buffer_version.h"
#include "layout/utils.h"
#include "parallel_to_pto_utils.h"
#include "transform/common/storage_size.h"
#include "vmi_alloc.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;
namespace pto_analysis = ::tvm::tl::pto;

namespace {

DataType VectorDType(DataType elem, int64_t lanes) {
  return elem.with_lanes(static_cast<int>(lanes));
}

const Op &VmiOp(const std::string &tail) { return Op::Get("tl.vmi." + tail); }

// This version keeps local DCE in Vectorize so
// its directly emitted TIR/PTODSL is cleaner and easier to inspect.
// Cleanup may later move to PTOAS canonicalization/DCE to reduce
// TileLang-specific code and maintenance; clean-output checks would then
// target the optimized PTOAS IR. The emitted IR must be valid and preserve
// program semantics even before DCE.
//
// Dead vector-chain elimination on one converted chunk body. The
// conversion can leave Bind statements whose Var is never referenced:
// source binds consumed only through the address alias environment
// (bind_env_) never use their converted Var, and an unused source bind
// strands its whole value chain (vci/vbrc/vadd/vload).
//
// The traversal is a scope-aware *reverse liveness* pass — a
// dead Bind must not survive just because it was wrapped in an AttrStmt
// or appears as the only statement of a body. The rules are:
//   1. A SeqStmt is processed back to front; `live` always holds the
//      vars everything *after* the current statement needs.
//   2. A Bind's LHS var is a definition, never a use. When the result is
//      not live and the RHS is discardable, the Bind is deleted and its
//      RHS inputs do NOT become live (so the dead chain collapses in one
//      pass); otherwise it is kept and its RHS inputs join `live`.
//   3. An AttrStmt body is cleaned in its own nested scope with a fresh
//      liveness set; only the vars actually referenced inside propagate
//      outward. Attribute node/value references are always uses, and the
//      attribute structure and evaluation position are preserved.
//   4. A bare Bind follows the same rules; when everything dies the
//      remains are a legal no-op (Evaluate(0)).
// Nothing is merged, reordered or otherwise rescheduled;
// referenced loads stay exactly where they were (vecadd keeps its three
// vloads), and Bind-free (frontend-inlined) bodies are untouched.
class DeadBindElim {
public:
  Stmt operator()(const Stmt &stmt) {
    std::set<const VarNode *> live;
    Stmt out = Run(stmt, &live);
    return out.defined() ? out : NoOp();
  }

private:
  static Stmt NoOp() { return Evaluate(make_zero(DataType::Int(32))); }

  static void CollectExprVars(const PrimExpr &expr,
                              std::set<const VarNode *> *live) {
    PostOrderVisit(expr, [&](const ObjectRef &n) {
      if (const auto *v = n.as<VarNode>()) {
        live->insert(v);
      }
    });
  }

  static void CollectStmtVars(const Stmt &stmt,
                              std::set<const VarNode *> *live) {
    PostOrderVisit(stmt, [&](const ObjectRef &n) {
      if (const auto *v = n.as<VarNode>()) {
        live->insert(v);
      }
    });
  }

  static bool DiscardableRhs(const PrimExpr &rhs) {
    // Only discard known read-only VMI calls, their address descriptors
    // and scalar bit operations. Verify excludes volatile loads and opaque
    // address computations, so ordinary UB reads are safe to drop too.
    static const std::set<std::string> kDiscardable = {
        "tl.vmi.vload",    "tl.vmi.vgather",   "tl.vmi.vbrc",
        "tl.vmi.vci",      "tl.vmi.vadd",      "tl.vmi.vsub",
        "tl.vmi.vmul",     "tl.vmi.vdiv",      "tl.vmi.vmin",
        "tl.vmi.vmax",     "tl.vmi.vmins",     "tl.vmi.vmaxs",
        "tl.vmi.vabs",     "tl.vmi.vexp",      "tl.vmi.vln",
        "tl.vmi.vsqrt",    "tl.vmi.vcvt",      "tl.vmi.vinterpret_cast",
        "tl.vmi.vcmp",     "tl.vmi.vcmps",     "tl.vmi.vsel",
        "tl.vmi.vand",     "tl.vmi.vor",       "tl.vmi.vnot",
        "tl.vmi.pair_get", "tl.vmi.vfloordiv", "tl.vmi.vfloormod",
        "tl.vmi.vshl",     "tl.vmi.vshls",     "tl.vmi.vshr",
        "tl.vmi.vshrs",    "tl.vmi.vxor",      "tl.access_ptr",
    };
    bool discardable = true;
    PostOrderVisit(rhs, [&](const ObjectRef &n) {
      if (const auto *call = n.as<CallNode>()) {
        const auto *op = call->op.as<OpNode>();
        const std::string name = op != nullptr ? op->name : "";
        if (kDiscardable.count(name) == 0 &&
            pto_analysis::GetPtoBitOp(GetRef<Call>(call)) ==
                pto_analysis::PtoBitOp::kNone) {
          discardable = false;
        }
      }
    });
    return discardable;
  }

  // Returns the kept statement, or an *undefined* Stmt when the statement
  // was deleted (only a Bind can be deleted). `live` is threaded from
  // later statements back to earlier ones.
  Stmt Run(const Stmt &stmt, std::set<const VarNode *> *live) {
    if (const auto *bind = stmt.as<BindNode>()) {
      if (live->count(bind->var.get()) == 0 && DiscardableRhs(bind->value)) {
        // Dead and safe to drop: the RHS inputs stay out of `live`, so a
        // chain feeding only this Bind collapses in the same pass.
        return Stmt();
      }
      // Kept: classic liveness — subtract the definition, add the uses.
      live->erase(bind->var.get());
      CollectExprVars(bind->value, live);
      return stmt;
    }
    if (const auto *seq = stmt.as<SeqStmtNode>()) {
      Array<Stmt> kept;
      for (auto it = seq->seq.rbegin(); it != seq->seq.rend(); ++it) {
        Stmt sub = Run(*it, live);
        if (sub.defined()) {
          kept.push_back(sub);
        }
      }
      if (kept.empty()) {
        return NoOp();
      }
      // std::reverse does not accept the ffi Array iterators on this
      // toolchain; re-append in reverse instead.
      Array<Stmt> forward;
      for (auto it = kept.rbegin(); it != kept.rend(); ++it) {
        forward.push_back(*it);
      }
      return SeqStmt::Flatten(forward);
    }
    if (const auto *attr = stmt.as<AttrStmtNode>()) {
      // Nested scope: clean the body with a fresh liveness set, then
      // propagate only the references that survive to its entry (external
      // uses; vars defined and used only inside never escape because the
      // converted Vars are unique objects). Attribute node/value
      // references are always uses and keep the structure.
      std::set<const VarNode *> body_live;
      Stmt body = Run(attr->body, &body_live);
      if (!body.defined()) {
        body = NoOp();
      }
      live->insert(body_live.begin(), body_live.end());
      if (auto ne = attr->node.try_cast<ObjectRef>()) {
        if (const auto *pe = ne.value().as<PrimExprNode>()) {
          CollectExprVars(GetRef<PrimExpr>(pe), live);
        }
      }
      CollectExprVars(attr->value, live);
      if (body.same_as(attr->body)) {
        return stmt;
      }
      return AttrStmt(attr->node, attr->attr_key, attr->value, body);
    }
    // Any other statement is always kept; all its Var occurrences are
    // uses.
    CollectStmtVars(stmt, live);
    return stmt;
  }
};

class VectorizeParallelToPTOImpl : public StmtExprMutator {
  using ValueInfo = pto::ValueInfo;
  using ValueKind = pto::ValueKind;
  using ValuePlan = pto::ValuePlan;

  explicit VectorizeParallelToPTOImpl(const PrimFunc &f) : values_(f) {}

public:
  static PrimFunc Substitute(PrimFunc f, bool relaxed_minmax) {
    VectorizeParallelToPTOImpl mutator(f);
    mutator.relaxed_minmax_ = relaxed_minmax;
    mutator.storage_.Build(f->body);
    PrimFuncNode *fptr = f.CopyOnWrite();
    fptr->body = mutator.VisitStmt(f->body);
    return GetRef<PrimFunc>(fptr);
  }

private:
  // ------------------------------------------------------------------
  // Unified unit discovery (shared rules with Verify).
  // A SIMD_VF region contains zero or more *sequential* parallel units.
  // Each unit is the outermost parallel For of a 1D loop or of a
  // two-layer adjacent Parallel nest (2D); a third parallel layer (or a
  // Parallel under an unsupported wrapper) is rejected by Verify and
  // defensively rejected here too.
  Stmt VisitStmt(const Stmt &stmt) final {
    auto saved = values_;
    auto saved_slots = promoted_;
    auto saved_binds = region_binds_;
    bool flat = values_.Enter(stmt);
    const size_t allocation_mark = active_allocations_.size();
    Stmt result = StmtExprMutator::VisitStmt(stmt);
    if (!flat) {
      active_allocations_.resize(allocation_mark);
      promoted_ = std::move(saved_slots);
      region_binds_ = std::move(saved_binds);
      values_ = std::move(saved);
    }
    return result;
  }

  Stmt VisitStmt_(const SBlockNode *op) final {
    for (const Buffer &buffer : op->alloc_buffers) {
      active_allocations_.push_back(buffer);
    }
    if (op->name_hint != "SIMD_VF" || in_region_) {
      Array<Stmt> prologue;
      if (in_region_)
        for (const Buffer &old : op->alloc_buffers)
          AllocatePrivateSlot(old, &prologue);
      auto block = Downcast<SBlock>(StmtExprMutator::VisitStmt_(op));
      if (prologue.empty())
        return block;
      auto body = SeqStmt::Flatten(prologue, block->body);
      block.CopyOnWrite()->body = std::move(body);
      return RemovePromotedAllocations(block);
    }
    // Shared region scan: the same implementation Verify uses, so
    // skip/reject/convert decisions cannot drift apart.
    const Stmt &region = op->body;
    pto_analysis::PtoRegionScan scan = pto_analysis::ScanPtoRegion(region);
    if (!scan.NeedsConversion()) {
      // Leave scalar and hand-written VMI regions on their original path.
      return StmtExprMutator::VisitStmt_(op);
    }
    ICHECK(!scan.has_unsupported_wrapper)
        << "[VectorizeParallelToPTO] internal error: unsupported wrapper "
           "structure passed Verify: "
        << scan.issue;
    ICHECK(!scan.has_tile_op_in_expression)
        << "[VectorizeParallelToPTO] direct tileops "
           "must be standalone Evaluate(Call) statements";
    in_region_ = true;
    lanes_ = op->annotations.at("tl.simdvf_lanes").as<IntImmNode>()->value;
    point_mask_ = std::nullopt;

    // Compute each inverse once for both mask planning and conversion.
    bool any_divisible = false;
    for (const For &unit : scan.units) {
      auto mapping = pto_analysis::InvertPtoLaneLayout(unit);
      any_divisible |= mapping.tail_lanes == 0;
      unit_mappings_.emplace(unit, std::move(mapping));
    }

    // Mask1 can guard a private assignment between two tail-only units.
    // Expand it over the full slot, independently of either unit's tail.
    local_registers_ = pto::InferPtoLocalRegisters(storage_, GetRef<SBlock>(op),
                                                   values_, lanes_);
    const auto &slots = storage_.Allocations(op);
    Array<Stmt> prologue;
    if (any_divisible || (scan.has_any_parallel && !slots.empty())) {
      shared_mask_ = Var("mask", DataType::Bool(static_cast<int>(lanes_)));
      IntImm size(DataType::Int(32), lanes_);
      prologue.push_back(
          Bind(shared_mask_, Call(shared_mask_.dtype(), VmiOp("create_mask"),
                                  {size}, {{"size", size}})));
    }
    for (const Buffer &old : op->alloc_buffers)
      AllocatePrivateSlot(old, &prologue);
    Stmt new_body = VisitStmt(region);
    // Scalar addresses and loop bounds bypass EmitLoad. Remove only verified
    // local predicates there, leaving UB and non-converting VFs untouched.
    new_body = IRTransform(
        new_body, nullptr,
        ffi::Function::FromTyped([&](const ObjectRef &node) -> ObjectRef {
          const auto *load = node.as<BufferLoadNode>();
          if (!load->predicate.defined() || !storage_.IsOrdinary(load->buffer))
            return node;
          ICHECK(is_one(arith::Analyzer().Simplify(load->predicate.value())));
          return BufferLoad(load->buffer, load->indices, std::nullopt,
                            load->span);
        }),
        Array<String>{"tirx.BufferLoad"});
    if (point_mask_.has_value())
      prologue.push_back(
          Bind(*point_mask_, Call(DataType::Bool(), VmiOp("create_mask"),
                                  {Integer(1)}, {{"size", Integer(1)}})));
    // VPTO requires mask definitions inside the vecscope.
    if (!prologue.empty()) {
      if (const auto *scope = new_body.as<AttrStmtNode>();
          scope && scope->attr_key == "tl.simdvf_scope")
        new_body = AttrStmt(scope->node, scope->attr_key, scope->value,
                            SeqStmt::Flatten(prologue, scope->body));
      else
        new_body = SeqStmt::Flatten(prologue, new_body);
    }
    in_region_ = false;
    unit_mappings_.clear();
    promoted_.clear();
    saved_bits_.clear();
    bit_slots_.clear();
    SBlock block = GetRef<SBlock>(op);
    block.CopyOnWrite()->body = std::move(new_body);
    return RemovePromotedAllocations(block);
  }

  // Preserve the lifetime of the original allocation. In particular a
  // standalone AllocBuffer inside a serial loop executes on every trip.
  void AllocatePrivateSlot(const Buffer &old, Array<Stmt> *out) {
    if (!storage_.IsPromoted(old->data))
      return;
    int width = storage_.Kind(old->data) == ValueKind::kOneLaneVmi ? 1 : lanes_;
    Buffer slot = decl_buffer(old->shape, old->dtype.with_lanes(width),
                              old->name + "_v", "local.var");
    promoted_.Set(old->data, slot);
    out->push_back(AllocBuffer(
        slot, {{attr::kVmiAllocKind, String(attr::kVmiAllocKindData)}}));
    if (old.scope() == "local.var") {
      auto zero = make_zero(old->dtype);
      PrimExpr initial =
          width == 1 ? ToPoint(zero, out) : BroadcastToLanes("zero", zero, out);
      out->push_back(BufferStore(slot, initial, {Integer(0)}));
    }
  }

  SBlock RemovePromotedAllocations(SBlock block) const {
    Array<Buffer> kept;
    for (const Buffer &b : block->alloc_buffers) {
      if (!storage_.IsPromoted(b->data))
        kept.push_back(b);
    }
    if (kept.size() != block->alloc_buffers.size()) {
      block.CopyOnWrite()->alloc_buffers = std::move(kept);
    }
    return block;
  }

  // Inter-unit vector expressions compute all lanes. Only the subsequent
  // store merges with a possible outer Mask1.
  Var ComputeMask() const { return in_unit_ ? active_mask_ : shared_mask_; }

  Var PointMask() {
    if (!point_mask_.has_value())
      point_mask_ = Var("point_mask", DataType::Bool());
    return *point_mask_;
  }

  PrimExpr ToPoint(const PrimExpr &value, Array<Stmt> *pre) {
    ICHECK(value.dtype().is_scalar());
    if (auto bits = BroadcastBits(value))
      return ReinterpretVector(ToPoint(bits.value(), pre), value.dtype(), pre);
    if (const auto *load = value.as<BufferLoadNode>();
        load && !load->predicate.defined() &&
        pto::UsePointLoad(load->buffer,
                          in_unit_ ? unit_mapping_.logical_extent : 1))
      return PointLoad(load, load->indices, pre);
    return EmitBind(
        "point",
        Call(value.dtype(), VmiOp("vbrc"), {value}, {{"size", Integer(1)}}),
        pre);
  }

  PrimExpr PointLoad(const BufferLoadNode *load, const Array<PrimExpr> &indices,
                     Array<Stmt> *pre) {
    // A one-element vload cannot carry the source access predicate.
    ICHECK(!load->predicate.defined() ||
           is_one(arith::Analyzer().Simplify(load->predicate.value())))
        << "[VectorizeParallelToPTO] cannot drop a non-trivial load predicate";
    const Buffer &buffer = load->buffer;
    PrimExpr ptr = Call(DataType::Handle(), tl::access_ptr(),
                        {BufferLoad(buffer, indices), Integer(1), Integer(1)});
    return EmitBind("point_load",
                    Call(buffer->dtype, VmiOp("vload"), {ptr, Integer(0)},
                         {{"size", Integer(1)}}),
                    pre);
  }

  Stmt PointStore(const PrimExpr &address, const PrimExpr &value) {
    auto ptr = Call(DataType::Handle(), tl::access_ptr(),
                    {address, Integer(1), Integer(2)});
    return Evaluate(
        Call(DataType::Void(), VmiOp("vstore"), {value, ptr, Integer(0)}));
  }

  // Region-level expressions are visited at the original statement, so a
  // guarded UB read is never hoisted past its scalar guard.
  Stmt VisitStmt_(const BindNode *op) final {
    if (!in_region_ || pto::IsExplicitSIMDCall(op->value)) {
      values_.Define(op->var);
      return StmtExprMutator::VisitStmt_(op);
    }
    Array<Stmt> pre;
    auto plan = Plan(op->value);
    PrimExpr value = EmitValue(plan, &pre);
    values_.Define(op->var, plan.result.kind);
    if (plan.result.kind == ValueKind::kVectorVmi) {
      Var wide(op->var->name_hint, value.dtype());
      region_binds_.Set(op->var, wide);
      return SeqStmt::Flatten(pre, Bind(wide, value));
    }
    if (plan.result.IsScalar()) {
      if (auto bits = BroadcastBits(value)) {
        // Keep the operand at its original binding before any UB updates.
        Var raw(op->var->name_hint + "_bits", bits.value().dtype());
        saved_bits_.Set(op->var, raw);
        return SeqStmt::Flatten(
            pre, Bind(raw, bits.value()),
            Bind(op->var, reinterpret(op->var.dtype(), raw)));
      }
    }
    return SeqStmt::Flatten(pre, Bind(op->var, value));
  }

  // Both a region initializer and an in-loop write use the same value
  // plan. The former has at most a Mask1, the latter a chunk/branch mask.
  Stmt StorePrivateSlot(const Buffer &slot, const ValuePlan &plan,
                        Map<Var, PrimExpr> *broadcasts = nullptr,
                        bool carry_overwrite = false) {
    Array<Stmt> pre;
    // Keep the scalar guard around lazy loads. Join on the vector slot
    // so two literal arms cannot fold into an unsupported scalar float select.
    if (const auto *choice = plan.expr.as<CallNode>();
        !in_unit_ && choice && choice->op.same_as(builtin::if_then_else()) &&
        pto::IsFloatFamily(plan.result.dtype)) {
      auto cond = EmitValue(plan.args[0], &pre);
      auto yes = StorePrivateSlot(slot, plan.args[1]);
      auto no = StorePrivateSlot(slot, plan.args[2]);
      return SeqStmt::Flatten(pre, IfThenElse(cond, yes, no));
    }
    auto value = EmitValue(plan, &pre);
    // Two slots initialized from the same one-lane Bind can share the
    // unmasked broadcast. Repeating it can exhaust VPTO's layout search
    // for multi-register values. Never reuse a load or a masked write.
    const bool point = slot->dtype.lanes() == 1;
    if (point) {
      value = Promote(value, plan.result, ValueKind::kOneLaneVmi, &pre);
    } else if (broadcasts && plan.result.IsPoint() && plan.expr.as<VarNode>()) {
      Var source = Downcast<Var>(plan.expr);
      if (auto previous = broadcasts->Get(source)) {
        value = previous.value();
      } else {
        value =
            Promote(value, plan.result, ValueKind::kVectorVmi, &pre, "init");
        broadcasts->Set(source, value);
      }
    } else {
      value = Promote(value, plan.result, ValueKind::kVectorVmi, &pre,
                      in_unit_ ? "brc" : "init");
    }
    ICHECK_EQ(value.dtype(), slot->dtype);
    PrimExpr mask;
    if (in_unit_) {
      if (carry_overwrite || unit_mapping_.tail_lanes ||
          !active_mask_.same_as(mask_var_))
        mask = active_mask_;
    } else if (region_mask_) {
      mask = point ? PrimExpr(*region_mask_)
                   : ExpandPredicate(*region_mask_, &pre);
    }
    if (mask.defined())
      value =
          EmitSelectValues(mask, value, BufferLoad(slot, {Integer(0)}), &pre);
    return SeqStmt::Flatten(pre, BufferStore(slot, value, {Integer(0)}));
  }

  Stmt VisitStmt_(const SeqStmtNode *op) final {
    if (!in_region_)
      return StmtExprMutator::VisitStmt_(op);
    // Only sibling stores can share a definition. Branches, loops and
    // lazy arms never export their temporaries to another scope.
    Map<Var, PrimExpr> broadcasts;
    Array<Stmt> result;
    for (const Stmt &stmt : op->seq) {
      if (const auto *store = stmt.as<BufferStoreNode>()) {
        result.push_back(VisitRegionStore(store, &broadcasts));
      } else {
        result.push_back(VisitStmt(stmt));
      }
    }
    return SeqStmt::Flatten(result);
  }

  Stmt VisitStmt_(const BufferStoreNode *op) final {
    return VisitRegionStore(op, nullptr);
  }

  Stmt VisitRegionStore(const BufferStoreNode *op,
                        Map<Var, PrimExpr> *broadcasts) {
    if (!in_region_ ||
        (op->predicate.defined() && !storage_.IsOrdinary(op->buffer)))
      return StmtExprMutator::VisitStmt_(op);
    Array<Stmt> pre;
    auto plan = Plan(op->value);
    if (auto slot = promoted_.Get(op->buffer->data))
      return StorePrivateSlot(slot.value(), plan, broadcasts);
    if (storage_.IsOrdinary(op->buffer)) {
      ICHECK(!region_mask_);
      ICHECK(plan.result.IsScalar());
      PrimExpr value = EmitValue(plan, &pre);
      if (BroadcastBits(value).defined())
        bit_slots_.insert(op->buffer->data.get());
      return SeqStmt::Flatten(pre, BufferStore(op->buffer, value, op->indices));
    }
    PrimExpr value = EmitValue(plan, &pre);
    if (!region_mask_.has_value()) {
      if (plan.result.IsPoint())
        return SeqStmt::Flatten(
            pre, PointStore(BufferLoad(op->buffer, op->indices), value));
      return SeqStmt::Flatten(pre, BufferStore(op->buffer, value, op->indices));
    }
    // A three-argument point store is unconditional. Under Mask1 use a
    // masked store only at a proven block boundary. For other addresses
    // the scalar pointer carries the whole displacement (including high bits).
    if (plan.result.IsScalar())
      value = ToPoint(value, &pre);
    auto ptr =
        Call(DataType::Handle(), tl::access_ptr(),
             {BufferLoad(op->buffer, op->indices), Integer(1), Integer(2)});
    int bits = op->buffer->dtype.bits();
    auto index = op->buffer->ElemOffset(op->indices)[0];
    PrimExpr write;
    if (analyzer_->CanProveEqual(floormod(index, 256 / bits), 0)) {
      write = Call(DataType::Void(), VmiOp("vstore"),
                   {value, ptr, Integer(0), *region_mask_});
    } else {
      auto zero =
          ToPoint(make_zero(DataType::UInt(bits == 32 ? 32 : 16)), &pre);
      write = Call(DataType::Void(), VmiOp("vscatter"),
                   {value, ptr, Integer(0), zero, *region_mask_});
    }
    return SeqStmt::Flatten(pre, Evaluate(write));
  }

  Stmt VisitStmt_(const EvaluateNode *op) final {
    if (!in_region_ || pto::IsExplicitSIMDCall(op->value))
      return StmtExprMutator::VisitStmt_(op);
    if (auto call = op->value.as<Call>()) {
      if (pto_analysis::IsPtoDirectReduce(*call))
        return LowerDirectReduce(*call, lanes_);
      if (pto_analysis::IsPtoFill(*call))
        return LowerFill(*call, lanes_);
    }
    Array<Stmt> pre;
    auto value = EmitValue(Plan(op->value), &pre);
    return SeqStmt::Flatten(pre, Evaluate(value));
  }

  Stmt VisitStmt_(const IfThenElseNode *op) final {
    auto saved = values_;
    if (!in_region_) {
      auto yes = VisitStmt(op->then_case);
      values_ = std::move(saved);
      Optional<Stmt> no;
      if (op->else_case.defined())
        no = VisitStmt(op->else_case.value());
      return IfThenElse(op->condition, yes, no, op->span);
    }
    Array<Stmt> pre;
    auto plan = Plan(op->condition);
    auto cond = EmitValue(plan, &pre);
    if (plan.result.IsScalar()) {
      Stmt yes = VisitStmt(op->then_case);
      values_ = std::move(saved);
      Optional<Stmt> no;
      if (op->else_case.defined())
        no = VisitStmt(op->else_case.value());
      return SeqStmt::Flatten(pre, IfThenElse(cond, yes, no));
    }
    // Snapshot both predicates before either arm writes. Keep the condition
    // at width one across units, then expand under each unit's own root mask.
    auto parent = region_mask_;
    Var root = parent.has_value() ? *parent : PointMask();
    auto intersect = [&](PrimExpr predicate) {
      return EmitBind("point_branch",
                      Call(DataType::Bool(), VmiOp("vand"), {root, predicate}),
                      &pre);
    };
    Var yes = intersect(cond);
    Var no;
    if (op->else_case.defined())
      no = intersect(EmitBind(
          "point_not", Call(DataType::Bool(), VmiOp("vnot"), {cond}), &pre));
    region_mask_ = yes;
    pre.push_back(VisitStmt(op->then_case));
    values_ = std::move(saved);
    if (op->else_case.defined()) {
      region_mask_ = no;
      pre.push_back(VisitStmt(op->else_case.value()));
    }
    region_mask_ = parent;
    return SeqStmt::Flatten(pre);
  }

  Stmt VisitStmt_(const AllocBufferNode *op) final {
    if (storage_.IsPromoted(op->buffer->data)) {
      Array<Stmt> allocation;
      AllocatePrivateSlot(op->buffer, &allocation);
      return SeqStmt::Flatten(allocation);
    }
    active_allocations_.push_back(op->buffer);
    return GetRef<Stmt>(op);
  }

  Stmt LowerDirectReduce(const Call &call, int64_t lanes) {
    pto_analysis::PtoDirectReducePlan plan =
        pto_analysis::PlanPtoDirectReduce(call, analyzer_, buffer_versions_);
    bool absolute = plan.operation == "abssum" || plan.operation == "absmax";
    bool sum = plan.operation == "sum" || plan.operation == "abssum";
    bool maximum = plan.operation == "max" || plan.operation == "absmax";
    auto i32 = [](int64_t value) { return IntImm(DataType::Int(32), value); };
    DataType vector_dtype = plan.accumulator_dtype.with_lanes(lanes);
    DataType mask_dtype = DataType::Bool(lanes);
    Buffer accumulator =
        tirx::decl_buffer({i32(1)}, vector_dtype, "reduce_acc", "local.var");
    Var chunk("reduce_chunk", DataType::Int(32));
    Var output("reduce_output", DataType::Int(32));
    Var reduction("reduce_index", DataType::Int(32));
    Var full_mask("reduce_domain", mask_dtype);
    Var active_mask("reduce_active", mask_dtype);
    auto mask = [&](const PrimExpr &active) {
      return Call(mask_dtype, VmiOp("create_mask"), {active},
                  {{"size", i32(lanes)}});
    };
    auto pointer = [&](const BufferRegion &region,
                       const Array<PrimExpr> &indices, int64_t extent, int rw) {
      return Call(DataType::Handle(), tl::access_ptr(),
                  {BufferLoad(region->buffer, indices), i32(extent), i32(rw)});
    };
    auto source_indices = [&](const PrimExpr &out, const PrimExpr &red) {
      Array<PrimExpr> indices;
      for (const Range &range : plan.source->region) {
        indices.push_back(range->min);
      }
      indices.Set(plan.source_prefix + plan.reduction_axis, red);
      if (plan.logical_rank == 2) {
        indices.Set(plan.source_prefix + plan.output_axis, out);
      }
      return indices;
    };
    auto destination_indices = [&](const PrimExpr &out) {
      Array<PrimExpr> indices;
      for (const Range &range : plan.destination->region) {
        indices.push_back(range->min);
      }
      indices.Set(plan.destination_output_axis, out);
      return indices;
    };
    auto load = [&](const PrimExpr &out, const PrimExpr &red,
                    Array<Stmt> *statements) {
      DataType src_dtype = plan.source->buffer->dtype;
      int64_t footprint =
          ((lanes + 2048 / src_dtype.bits() - 1) / (2048 / src_dtype.bits())) *
          (2048 / src_dtype.bits());
      PrimExpr value = EmitBind(
          "reduce_load",
          Call(src_dtype.with_lanes(lanes), VmiOp("vload"),
               {pointer(plan.source, source_indices(out, red), footprint, 1),
                i32(0)},
               {{"size", i32(lanes)}}),
          statements);
      if (src_dtype != plan.accumulator_dtype) {
        value =
            EmitBind("reduce_cast",
                     Call(vector_dtype, VmiOp("vcvt"), {value},
                          {{"to_dtype",
                            StringImm(TvmDtypeName(plan.accumulator_dtype))}}),
                     statements);
      }
      if (absolute && !plan.accumulator_dtype.is_uint()) {
        value =
            EmitBind("reduce_abs", Call(vector_dtype, VmiOp("vabs"), {value}),
                     statements);
      }
      return value;
    };
    auto read_accumulator = [&]() { return BufferLoad(accumulator, {i32(0)}); };
    const char *fold_name = sum ? "vadd" : maximum ? "vmax" : "vmin";
    auto seed = [&](const PrimExpr &first, const PrimExpr &active,
                    Array<Stmt> *statements) -> PrimExpr {
      if (plan.operation != "absmax") {
        return first;
      }
      // Match the common Ascend/CUDA reducer's zero-initialized partial
      PrimExpr zero = EmitBind("reduce_zero",
                               Call(vector_dtype, VmiOp("vbrc"),
                                    {make_zero(plan.accumulator_dtype)},
                                    {{"size", i32(lanes)}}),
                               statements);
      return EmitBind("reduce_seed",
                      Call(vector_dtype, VmiOp("vmax"), {zero, first, active}),
                      statements);
    };
    Array<Stmt> body;
    if (plan.reduce_across_lanes) {
      PrimExpr first = load(output, i32(0), &body);
      first = seed(first, full_mask, &body);
      body.push_back(BufferStore(accumulator, first, {i32(0)}));
      auto accumulate = [&](const PrimExpr &red, const PrimExpr &active,
                            bool keep_inactive) {
        Array<Stmt> update;
        PrimExpr next = load(output, red, &update);
        PrimExpr folded = EmitBind("reduce_fold",
                                   Call(vector_dtype, VmiOp(fold_name),
                                        {read_accumulator(), next, active}),
                                   &update);
        if (keep_inactive) {
          folded = EmitBind("reduce_merge",
                            Call(vector_dtype, VmiOp("vsel"),
                                 {active, folded, read_accumulator()}),
                            &update);
        }
        update.push_back(BufferStore(accumulator, folded, {i32(0)}));
        return SeqStmt::Flatten(update);
      };
      int64_t full_chunks = plan.reduction_extent / lanes;
      int64_t tail_lanes = plan.reduction_extent % lanes;
      // The seed already covers the first chunk. Complete chunks need no
      // remaining-lane calculation or merge with the previous accumulator.
      if (full_chunks > 1) {
        body.push_back(For(chunk, i32(1), i32(full_chunks - 1),
                           ForKind::kSerial,
                           accumulate(chunk * i32(lanes), full_mask, false)));
      }
      if (full_chunks > 0 && tail_lanes != 0) {
        body.push_back(Bind(active_mask, mask(i32(tail_lanes))));
        body.push_back(accumulate(i32(full_chunks * lanes), active_mask, true));
      }
      ffi::Map<ffi::String, ObjectRef> annotations;
      if (sum && plan.accumulator_dtype.is_float()) {
        annotations.Set("reassoc", IntImm(DataType::Bool(), 1));
      }
      const char *reduce_name = sum ? "vcadd" : maximum ? "vcmax" : "vcmin";
      PrimExpr result =
          EmitBind("reduce_result",
                   Call(plan.accumulator_dtype, VmiOp(reduce_name),
                        {read_accumulator(), full_mask}, annotations),
                   &body);
      if (!plan.clear) {
        PrimExpr previous = EmitBind(
            "reduce_previous",
            Call(plan.accumulator_dtype, VmiOp("vload"),
                 {pointer(plan.destination, destination_indices(output), 1, 1),
                  i32(0)},
                 {{"size", i32(1)}}),
            &body);
        PrimExpr one = EmitBind("reduce_one",
                                Call(DataType::Bool(), VmiOp("create_mask"),
                                     {i32(1)}, {{"size", i32(1)}}),
                                &body);
        // Merge the previous output only after the cross-lane reduction;
        // seeding every lane with it would count it VL times for sum.
        result = EmitBind("reduce_update",
                          Call(plan.accumulator_dtype, VmiOp(fold_name),
                               {previous, result, one}),
                          &body);
      }
      body.push_back(Evaluate(Call(
          DataType::Void(), VmiOp("vstore"),
          {result, pointer(plan.destination, destination_indices(output), 1, 2),
           i32(0)})));
      Stmt output_loop = For(output, i32(0), i32(plan.output_extent),
                             ForKind::kSerial, SeqStmt::Flatten(body));
      Stmt compute = SeqStmt::Flatten(
          Bind(full_mask, mask(i32(std::min(plan.reduction_extent, lanes)))),
          output_loop);
      return SeqStmt::Flatten(AllocBuffer(accumulator),
                              AttrStmt(accumulator->data, "tl.vmi.alloc_kind",
                                       StringImm("data"), compute));
    }
    body.push_back(
        Bind(active_mask, mask(i32(plan.output_extent) - chunk * i32(lanes))));
    PrimExpr first = load(chunk * i32(lanes), i32(0), &body);
    first = seed(first, active_mask, &body);
    body.push_back(BufferStore(accumulator, first, {i32(0)}));
    Array<Stmt> update;
    PrimExpr next = load(chunk * i32(lanes), reduction, &update);
    PrimExpr folded = EmitBind("reduce_fold",
                               Call(vector_dtype, VmiOp(fold_name),
                                    {read_accumulator(), next, active_mask}),
                               &update);
    update.push_back(BufferStore(accumulator, folded, {i32(0)}));
    if (plan.reduction_extent > 1) {
      body.push_back(For(reduction, i32(1), i32(plan.reduction_extent - 1),
                         ForKind::kSerial, SeqStmt::Flatten(update)));
    }
    if (!plan.clear) {
      int64_t physical_lanes = 2048 / plan.accumulator_dtype.bits();
      int64_t footprint =
          ((lanes + physical_lanes - 1) / physical_lanes) * physical_lanes;
      PrimExpr previous = EmitBind(
          "reduce_previous",
          Call(vector_dtype, VmiOp("vload"),
               {pointer(plan.destination,
                        destination_indices(chunk * i32(lanes)), footprint, 1),
                i32(0)},
               {{"size", i32(lanes)}}),
          &body);
      PrimExpr combined =
          EmitBind("reduce_update",
                   Call(vector_dtype, VmiOp(fold_name),
                        {previous, read_accumulator(), active_mask}),
                   &body);
      body.push_back(BufferStore(accumulator, combined, {i32(0)}));
    }
    body.push_back(Evaluate(
        Call(DataType::Void(), VmiOp("vstore"),
             {read_accumulator(),
              pointer(plan.destination, destination_indices(chunk * i32(lanes)),
                      lanes, 2),
              i32(0), active_mask})));
    // Full chunks and the tail use the same vector reduction. Loads may read
    // complete physical lanes; active_mask limits the fold and output store.
    int64_t chunks = (plan.output_extent + lanes - 1) / lanes;
    Stmt compute = For(chunk, i32(0), i32(chunks), ForKind::kSerial,
                       SeqStmt::Flatten(body));
    return SeqStmt::Flatten(AllocBuffer(accumulator),
                            AttrStmt(accumulator->data, "tl.vmi.alloc_kind",
                                     StringImm("data"), compute));
  }

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == tirx::attr::thread_extent) {
      if (const auto *iv = op->node.as<IterVarNode>()) {
        auto launch = analyzer_->Clone();
        launch->Bind(iv->var, Range::FromMinExtent(make_zero(iv->var.dtype()),
                                                   op->value));
        auto *previous = analyzer_;
        analyzer_ = launch.get();
        auto result = StmtExprMutator::VisitStmt_(op);
        analyzer_ = previous;
        return result;
      }
    }
    if (op->attr_key == tl::attr::kBufferVersion) {
      BufferVersionMap saved = buffer_versions_;
      for (const auto &[storage, count] : op->node.cast<BufferVersionMap>()) {
        buffer_versions_.Set(storage, count);
      }
      Stmt result = StmtExprMutator::VisitStmt_(op);
      buffer_versions_ = std::move(saved);
      return result;
    }
    return StmtExprMutator::VisitStmt_(op);
  }

  Stmt LowerFill(const Call &call, int64_t lanes) {
    pto_analysis::PtoFillPlan plan =
        pto_analysis::PlanPtoFill(call, analyzer_, buffer_versions_);
    auto i32 = [](int64_t value) { return IntImm(DataType::Int(32), value); };
    Buffer dst = plan.destination->buffer;
    Array<Stmt> statements;
    // Materialize the uniform value before any generated stores, including
    // when the input reads the destination.
    auto value_plan = Plan(plan.value);
    PrimExpr value = EmitValue(value_plan, &statements);
    if (const auto *load = value.as<BufferLoadNode>();
        load && value_plan.result.IsScalar()) {
      value = PointLoad(load, load->indices, &statements);
      value_plan.result.kind = ValueKind::kOneLaneVmi;
    }
    PrimExpr vector =
        Promote(value, value_plan.result, ValueKind::kVectorVmi, &statements);
    int64_t full_chunks = plan.run_extent / lanes;
    int64_t tail_lanes = plan.run_extent % lanes;
    Var row("fill_row", DataType::Int(32));
    Var chunk("fill_chunk", DataType::Int(32));
    Array<PrimExpr> indices;
    for (const Range &range : plan.destination->region) {
      indices.push_back(range->min);
    }
    if (plan.outer_axis >= 0) {
      indices.Set(plan.outer_axis, row);
    }
    auto store = [&](const PrimExpr &offset, const PrimExpr &mask) {
      Array<PrimExpr> at = indices;
      at.Set(plan.continuous_axis, offset);
      PrimExpr pointer = Call(DataType::Handle(), tl::access_ptr(),
                              {BufferLoad(dst, at), i32(lanes), i32(2)});
      return Evaluate(Call(DataType::Void(), VmiOp("vstore"),
                           {vector, pointer, i32(0), mask}));
    };
    Array<Stmt> body;
    if (full_chunks > 0) {
      PrimExpr mask = EmitBind("fill_mask",
                               Call(DataType::Bool(lanes), VmiOp("create_mask"),
                                    {i32(lanes)}, {{"size", i32(lanes)}}),
                               &statements);
      body.push_back(For(chunk, i32(0), i32(full_chunks), ForKind::kSerial,
                         store(chunk * i32(lanes), mask)));
    }
    if (tail_lanes != 0) {
      PrimExpr tail_mask =
          EmitBind("fill_tail_mask",
                   Call(DataType::Bool(lanes), VmiOp("create_mask"),
                        {i32(tail_lanes)}, {{"size", i32(lanes)}}),
                   &statements);
      body.push_back(store(i32(full_chunks * lanes), tail_mask));
    }
    Stmt stores = SeqStmt::Flatten(body);
    if (plan.outer_axis >= 0) {
      stores =
          For(row, i32(0), i32(plan.outer_extent), ForKind::kSerial, stores);
    }
    statements.push_back(stores);
    return SeqStmt::Flatten(statements);
  }

  Stmt VisitStmt_(const ForNode *op) final {
    if (in_region_ && op->kind == ForKind::kParallel &&
        pto::UsesExplicitSIMD(op->body))
      return GetRef<Stmt>(op);
    auto it = unit_mappings_.find(GetRef<For>(op));
    if (it != unit_mappings_.end()) {
      return ConvertUnit(it->first, it->second);
    }
    std::optional<pto::ScopedPtoLoopBounds> bounds;
    if (op->kind == ForKind::kSerial || op->kind == ForKind::kThreadBinding)
      bounds.emplace(analyzer_, GetRef<For>(op));
    Stmt result = StmtExprMutator::VisitStmt_(op);
    if (!in_region_ || op->kind != ForKind::kSerial)
      return result;
    return GuardEmptySerial(op, Downcast<For>(result));
  }

  // Bisheng 9.2.1 can rotate a VF loop that only overwrites a carried
  // value into a VLOOP with max(extent, 0) + 1 trips. In particular, a
  // constant overwrite then clobbers the initial value on the empty path.
  // Guard the source loop, keeping its bound evaluation at loop entry.
  Stmt GuardEmptySerial(const ForNode *source, For loop) {
    if (loop->extent.as<IntImmNode>() || analyzer_->CanProve(loop->extent > 0))
      return loop;
    bool writes_local = false;
    PostOrderVisit(source->body, [&](const ObjectRef &node) {
      if (const auto *store = node.as<BufferStoreNode>())
        writes_local |= storage_.IsOrdinary(store->buffer);
    });
    if (!writes_local)
      return loop;
    PrimExpr extent = loop->extent;
    Var count("serial_extent", extent.dtype());
    loop.CopyOnWrite()->extent = count;
    return SeqStmt::Flatten(Bind(count, extent), IfThenElse(count > 0, loop));
  }

  // ------------------------------------------------------------------
  // Per-unit conversion
  // ------------------------------------------------------------------
  Stmt ConvertUnit(const For &loop,
                   const pto_analysis::PtoInverseMapping &mapping) {
    // The inverse mapping comes from the region entry: it is the shared
    // source of truth for lanes, the mask plan and the body conversion
    // (see InvertPtoLaneLayout).
    // Reset per-unit conversion state.
    bind_env_.clear();
    value_map_.clear();
    floor_.Reset();
    active_extent_ = {};
    tmp_counter_ = 0;
    // Keep the complete mapping (2D fields included) for the
    // per-access analysis calls in ConvertBody.
    unit_mapping_ = mapping;
    pto::SetPtoIndexStorage(&unit_mapping_, loop, local_registers_);
    values_.AddVmiRegisters(&unit_mapping_);
    WithGroup<arith::ConstraintContext> bounds;
    bounds.Emplace(analyzer_,
                   mapping.chunk_var >= 0 &&
                       mapping.chunk_var < make_const(mapping.chunk_var.dtype(),
                                                      mapping.chunk_count));
    if (auto kept = mapping.SerialVar())
      bounds.Emplace(analyzer_,
                     *kept >= 0 && *kept < make_const((*kept).dtype(),
                                                      mapping.SerialExtent()));

    // For a 2D unit the vectorized coordinate is the selected
    // dimension; the other one stays a serial loop var. The converted
    // body is the innermost compute body.
    const ForNode *inner = nullptr;
    if (const auto *body_for = loop->body.as<ForNode>()) {
      if (body_for->kind == ForKind::kParallel) {
        inner = body_for;
      }
    }
    const Var vector_var =
        mapping.is_2d
            ? (mapping.select_inner ? mapping.inner_var : mapping.outer_var)
            : loop->loop_var;
    loop_var_ = vector_var;
    lanes_ = mapping.lanes;
    // The chunk loop covers the padded chunk count Q = P / L
    // (mapping.chunk_count), which includes the tail chunk of a
    // non-divisible extent.
    nchunks_ = mapping.chunk_count;
    chunk_var_ = Var("q", vector_var.dtype());
    lane_var_ = mapping.lane_var; // analysis placeholder; never escapes
    chunk_analysis_ = mapping.chunk_var;

    // The substitution loop_var -> chunk_analysis_ * L + lane_var_ drives
    // all address/index rewriting (same expression the shared helper
    // uses).
    lane_indexed_expr_ = mapping.index_expr;

    // A divisible extent uses the caller's shared full mask (constant
    // across chunks). A non-divisible extent gets a per-unit scalar
    // `remaining` that starts at the logical extent E and decreases by L
    // per chunk; each chunk binds a dynamic create_mask(remaining, L)
    // before the body and updates remaining at the chunk end. The tail
    // chunk's mask zeroes the lanes past E, which protects the store
    // (loads still read the full padded range — the caller guarantees
    // its readability; the store mask never widens a write past E).
    // The mask var must exist before the body conversion: the
    // converted vstore/vadd reference it while the body is built.
    const bool has_tail = mapping.tail_lanes != 0;
    if (!has_tail) {
      mask_var_ = shared_mask_;
    } else {
      // decl_buffer shapes the Var with a local.var pointer type; the
      // codegen reads the scope from there and emits the scalar
      // local-variable form the PTODSL surface expects.
      remaining_buffer_ =
          tirx::decl_buffer({IntImm(DataType::Int(32), 1)}, DataType::Int(32),
                            "remaining", "local.var");
      // The per-chunk mask bind is emitted inside the chunk loop below;
      // this var is what it binds and what the body references.
      mask_var_ = Var("mask", DataType::Bool(static_cast<int>(lanes_)));
      // Descriptors cover the logical prefix in the compact version slot.
      // The vload instruction still reads the full width.
      active_extent_ = mapping.ActiveLanes(chunk_var_);
    }
    // Start each unit with its root mask and any outer predicate. A
    // lane-varying conditional narrows it for its own arms only; statements
    // after the conditional (and statements in a serial shell) keep the
    // surrounding active mask.
    active_mask_ = mask_var_;

    in_unit_ = true;
    // Convert the unit body statements in order. For a 2D unit this is
    // the innermost compute body; the outer (kept) coordinate is
    // re-emitted as a serial loop around the chunk loop.
    Array<Stmt> unit_stmts;
    if (region_mask_.has_value())
      active_mask_ = Downcast<Var>(ExpandPredicate(*region_mask_, &unit_stmts));
    // Only address consumers may request algebraic scalarization of saved
    // integer coordinates. Ordinary computation uses value classification,
    // without applying the loaded-index dtype contract to its Cast inputs.
    address_vars_.clear();
    std::vector<Bind> definitions;
    std::unordered_set<BufferLoad, ObjectPtrHash, ObjectPtrEqual> address_loads;
    std::function<void(const PrimExpr &)> collect_address_vars =
        [&](const PrimExpr &expr) {
          PostOrderVisit(expr, [&](const ObjectRef &node) {
            if (auto var = node.as<Var>()) {
              address_vars_.insert(*var);
            } else if (auto load = node.as<BufferLoad>();
                       load && address_loads.insert(*load).second) {
              // The ordinary visitor skips view metadata at load sites.
              for (const PrimExpr &offset :
                   (*load)->buffer->ElemOffset((*load)->indices)) {
                collect_address_vars(offset);
              }
            }
          });
        };
    auto collect_access = [&](const Buffer &buffer,
                              const Array<PrimExpr> &indices) {
      for (const PrimExpr &index : indices) {
        collect_address_vars(index);
      }
      // View strides and origins can capture Bind values too.
      for (const PrimExpr &offset : buffer->ElemOffset(indices)) {
        collect_address_vars(offset);
      }
    };
    PostOrderVisit(loop->body, [&](const ObjectRef &node) {
      if (const auto *bind = node.as<BindNode>()) {
        definitions.push_back(GetRef<Bind>(bind));
      } else if (const auto *load = node.as<BufferLoadNode>()) {
        collect_access(load->buffer, load->indices);
      } else if (const auto *store = node.as<BufferStoreNode>()) {
        collect_access(store->buffer, store->indices);
      }
    });
    // In verified SSA every dependency precedes its use.
    for (auto it = definitions.rbegin(); it != definitions.rend(); ++it) {
      if (address_vars_.count((*it)->var)) {
        collect_address_vars((*it)->value);
      }
    }
    ConvertBody(inner != nullptr ? static_cast<const Stmt &>(inner->body)
                                 : static_cast<const Stmt &>(loop->body),
                &unit_stmts);

    in_unit_ = false;
    // Drop binds whose value is never used (address-only aliases and
    // unused source binds strand vci/vbrc/vadd/vload chains) before the
    // chunk loop is built.
    Stmt eliminated = DeadBindElim()(SeqStmt::Flatten(unit_stmts));
    eliminated = ShareFloorDivMod(eliminated);
    Array<Stmt> chunk_seq;
    if (!has_tail) {
      chunk_seq.push_back(std::move(eliminated));
    } else {
      // Per-chunk mask bind + body + remaining update, in that order.
      // mask_var_ was created before the body conversion.
      PrimExpr remaining_load =
          BufferLoad(remaining_buffer_, {make_zero(DataType::Int(32))});
      PrimExpr mask_value =
          Call(DataType::Bool(static_cast<int>(lanes_)), VmiOp("create_mask"),
               {remaining_load},
               {{"size", IntImm(DataType::Int(32), static_cast<int>(lanes_))}});
      chunk_seq.push_back(Bind(mask_var_, mask_value));
      chunk_seq.push_back(std::move(eliminated));
      PrimExpr next_remaining =
          remaining_load -
          IntImm(DataType::Int(32), static_cast<int64_t>(lanes_));
      chunk_seq.push_back(BufferStore(remaining_buffer_, next_remaining,
                                      {make_zero(DataType::Int(32))}));
    }
    Stmt chunk_body = SeqStmt::Flatten(chunk_seq);
    Stmt chunk_loop =
        For(chunk_var_, make_zero(chunk_var_->dtype),
            IntImm(chunk_var_->dtype, static_cast<int64_t>(nchunks_)),
            ForKind::kSerial, chunk_body);
    if (inner == nullptr) {
      if (!has_tail) {
        return chunk_loop;
      }
      // remaining lives across the whole chunk loop: declare it, set it
      // to E once before the loop.
      Stmt init =
          BufferStore(remaining_buffer_,
                      IntImm(DataType::Int(32),
                             static_cast<int64_t>(mapping.logical_extent)),
                      {make_zero(DataType::Int(32))});
      return SeqStmt::Flatten(AllocBuffer(remaining_buffer_),
                              SeqStmt::Flatten(init, chunk_loop));
    }
    // 2D: keep the non-vectorized coordinate as the outer
    // serial loop; the vectorized dimension becomes the chunk loop.
    const Var kept_var =
        mapping.select_inner ? loop->loop_var : inner->loop_var;
    const int64_t kept_extent =
        mapping.select_inner ? mapping.outer_extent : mapping.inner_extent;
    Stmt kept_body = chunk_loop;
    if (has_tail) {
      // remaining resets to E inside the kept loop: every row starts a
      // fresh recursion, so rows are independent and the tail chunk of
      // each row masks exactly that row's tail lanes.
      Stmt init =
          BufferStore(remaining_buffer_,
                      IntImm(DataType::Int(32),
                             static_cast<int64_t>(mapping.logical_extent)),
                      {make_zero(DataType::Int(32))});
      kept_body = SeqStmt::Flatten(init, chunk_loop);
    }
    Stmt kept_loop =
        For(kept_var, make_zero(kept_var->dtype),
            IntImm(kept_var->dtype, static_cast<int64_t>(kept_extent)),
            ForKind::kSerial, kept_body);
    Stmt result =
        has_tail ? SeqStmt::Flatten(AllocBuffer(remaining_buffer_), kept_loop)
                 : kept_loop;
    return result;
  }

  // Materialize the chunk base. Keep the lazy condition intact and expose
  // any common alignment factor to both the final UB check and PTOAS.
  PrimExpr BindChunkToQ(const PrimExpr &expr, int store_bits = 0) {
    class Replacer : public ExprMutator {
    public:
      Replacer(const VarNode *from, const Var &to, arith::Analyzer *analyzer,
               int store_bits)
          : from_(from), to_(to), analyzer_(analyzer), store_bits_(store_bits) {
      }

      PrimExpr VisitExpr_(const VarNode *op) final {
        if (op == from_) {
          return to_;
        }
        return ffi::GetRef<PrimExpr>(op);
      }

      PrimExpr VisitExpr_(const CallNode *op) final {
        auto call = Downcast<Call>(ExprMutator::VisitExpr_(op));
        if (!op->op.same_as(builtin::if_then_else()) || !op->dtype.is_int() ||
            op->dtype.bits() < 32)
          return call;

        auto a = call->args[1], b = call->args[2];
        // e.g. (p ? (8 // k) * 8 : 0) -> (p ? 8 // k : 0) * 8.
        // Neither arm is speculated. The physical base and any remaining
        // offsets still have to pass the final alignment check.
        if (!store_bits_)
          return call;
        auto scale = IntImm(op->dtype, 32 * 8 / store_bits_);
        if (!analyzer_->CanProveEqual(floormod(a, scale), 0) ||
            !analyzer_->CanProveEqual(floormod(b, scale), 0))
          return call;
        return if_then_else(call->args[0],
                            analyzer_->Simplify(floordiv(a, scale)),
                            analyzer_->Simplify(floordiv(b, scale))) *
               scale;
      }

    private:
      const VarNode *from_;
      Var to_;
      arith::Analyzer *analyzer_;
      int store_bits_;
    };
    return Replacer(chunk_analysis_.get(), chunk_var_, analyzer_,
                    store_bits)(expr);
  }

  // Rewrite Var references inside metadata objects through value_map_
  // Follows containers (Array/Map) structurally; PrimExprs get a
  // var substitution.
  ObjectRef RemapMetadataVars(const ObjectRef &obj) const {
    if (!obj.defined()) {
      return obj;
    }
    if (const auto *expr = obj.as<PrimExprNode>()) {
      class RemapVars : public ExprMutator {
      public:
        RemapVars(const Map<Var, Var> &vmap) : vmap_(vmap) {}
        PrimExpr VisitExpr_(const BufferLoadNode *op) final {
          auto load = Downcast<BufferLoad>(ExprMutator::VisitExpr_(op));
          if (load->predicate.defined()) {
            // Unit access predicates have already been proved constant true.
            return BufferLoad(load->buffer, load->indices, std::nullopt,
                              load->span);
          }
          return load;
        }
        PrimExpr VisitExpr_(const VarNode *op) final {
          auto it = vmap_.find(GetRef<Var>(op));
          if (it != vmap_.end()) {
            return (*it).second;
          }
          return GetRef<PrimExpr>(op);
        }

      private:
        const Map<Var, Var> &vmap_;
      };
      return RemapVars(value_map_)(GetRef<PrimExpr>(expr));
    }
    // Containers are rejected by Verify (metadata must be a PrimExpr);
    // reaching here with one is an internal error.
    ICHECK(obj.as<PrimExprNode>() == nullptr)
        << "[VectorizeParallelToPTO] internal error: container metadata "
           "passed Verify";
    return obj;
  }

  PrimExpr SubstituteLaneZero(const PrimExpr &expr) const {
    return pto::SubstituteVar(expr, lane_var_.get(),
                              make_zero(lane_var_.dtype()));
  }

  // ------------------------------------------------------------------
  // Statement conversion (pre-binds first, then the statement)
  // ------------------------------------------------------------------
  bool HasLocalAllocation(const Var &data) const {
    return std::any_of(
        active_allocations_.begin(), active_allocations_.end(),
        [&](const Buffer &buffer) { return buffer->data.same_as(data); });
  }

  bool TrackFloorOperand(const PrimExpr &expr, size_t *valid_from) const {
    if (const auto *load = expr.as<BufferLoadNode>()) {
      if (!HasLocalAllocation(load->buffer->data) ||
          load->predicate.defined()) {
        return false;
      }
      for (const PrimExpr &offset : load->buffer->ElemOffset(load->indices)) {
        if (SideEffect(offset) != CallEffectKind::kPure) {
          return false;
        }
      }
      *valid_from = std::max(*valid_from, floor_.unknown_write);
      auto it = floor_.writes.find(load->buffer->data);
      if (it != floor_.writes.end()) {
        *valid_from = std::max(*valid_from, it->second);
      }
      return true;
    }
    return SideEffect(expr) == CallEffectKind::kPure;
  }

  static bool SameFloorOperand(const PrimExpr &lhs, const PrimExpr &rhs) {
    if (const auto *lhs_load = lhs.as<BufferLoadNode>()) {
      const auto *rhs_load = rhs.as<BufferLoadNode>();
      // Structural equality can map different Buffer data vars to each other.
      return rhs_load && lhs_load->buffer.same_as(rhs_load->buffer) &&
             StructuralEqual()(lhs_load->indices, rhs_load->indices);
    }
    return StructuralEqual()(lhs, rhs);
  }

  struct FloorKey {
    PrimExpr lhs;
    PrimExpr rhs;

    bool operator==(const FloorKey &other) const {
      return SameFloorOperand(lhs, other.lhs) &&
             SameFloorOperand(rhs, other.rhs);
    }
  };

  struct FloorKeyHash {
    static size_t HashOperand(const PrimExpr &expr) {
      if (const auto *load = expr.as<BufferLoadNode>()) {
        return ffi::details::StableHashCombine(ObjectPtrHash()(load->buffer),
                                               StructuralHash()(load->indices));
      }
      return StructuralHash()(expr);
    }

    size_t operator()(const FloorKey &key) const {
      return ffi::details::StableHashCombine(HashOperand(key.lhs),
                                             HashOperand(key.rhs));
    }
  };

  struct FloorDivModState {
    std::vector<Array<Var>> groups;
    std::unordered_map<FloorKey, size_t, FloorKeyHash> available_groups;
    std::unordered_map<Var, size_t, ObjectPtrHash, ObjectPtrEqual> writes;
    size_t unknown_write = 0;

    void Reset() {
      groups.clear();
      available_groups.clear();
      writes.clear();
      unknown_write = 0;
    }
  };

  void TrackFloorResult(const PrimExpr &lhs, const PrimExpr &rhs,
                        const Var &result) {
    size_t valid_from = 0;
    if (!TrackFloorOperand(lhs, &valid_from) ||
        !TrackFloorOperand(rhs, &valid_from)) {
      return;
    }
    auto [it, inserted] = floor_.available_groups.try_emplace(
        FloorKey{lhs, rhs}, floor_.groups.size());
    if (inserted || it->second < valid_from) {
      it->second = floor_.groups.size();
      floor_.groups.emplace_back();
    }
    floor_.groups[it->second].push_back(result);
  }

  void InvalidateFloorReads(const Var &data) {
    // Group indices are append-only. A write invalidates earlier groups
    // reading this allocation (including views), but never pure SSA operands.
    if (floor_.available_groups.empty()) {
      return;
    }
    if (HasLocalAllocation(data)) {
      floor_.writes[data] = floor_.groups.size();
    } else {
      floor_.unknown_write = floor_.groups.size();
    }
  }

  Stmt ShareFloorDivMod(const Stmt &body) {
    if (std::none_of(
            floor_.groups.begin(), floor_.groups.end(),
            [](const Array<Var> &group) { return group.size() > 1; })) {
      return body;
    }
    using BindMap =
        std::unordered_map<Var, Bind, ObjectPtrHash, ObjectPtrEqual>;
    using Replacements =
        std::unordered_map<Var, Stmt, ObjectPtrHash, ObjectPtrEqual>;
    BindMap live_floors;
    PostOrderVisit(body, [&](const ObjectRef &node) {
      const auto *bind = node.as<BindNode>();
      const auto *call = bind ? bind->value.as<CallNode>() : nullptr;
      if (call && (call->op.same_as(VmiOp("vfloordiv")) ||
                   call->op.same_as(VmiOp("vfloormod")))) {
        live_floors.emplace(bind->var, GetRef<Bind>(bind));
      }
    });

    Replacements replacements;
    for (const Array<Var> &group : floor_.groups) {
      std::vector<Bind> binds;
      bool has_quotient = false;
      bool has_remainder = false;
      for (const Var &result : group) {
        auto it = live_floors.find(result);
        if (it == live_floors.end()) {
          continue;
        }
        const auto *call = it->second->value.as<CallNode>();
        has_quotient |= call->op.same_as(VmiOp("vfloordiv"));
        has_remainder |= call->op.same_as(VmiOp("vfloormod"));
        binds.push_back(it->second);
      }
      if (!has_quotient || !has_remainder) {
        continue;
      }
      const auto *first = binds.front()->value.as<CallNode>();
      Var pair("divmod_" + std::to_string(tmp_counter_++), first->dtype);
      Bind compute(pair,
                   Call(first->dtype, VmiOp("vfloordivmod"), first->args));
      for (const Bind &bind : binds) {
        const auto *call = bind->value.as<CallNode>();
        const bool is_mod = call->op.same_as(VmiOp("vfloormod"));
        Bind project(bind->var, Call(call->dtype, VmiOp("pair_get"),
                                     {pair, Integer(is_mod ? 1 : 0)}));
        replacements.emplace(bind->var, bind.same_as(binds.front())
                                            ? SeqStmt::Flatten(compute, project)
                                            : Stmt(project));
      }
    }
    if (replacements.empty()) {
      return body;
    }
    Stmt shared = IRTransform(
        body, nullptr,
        ffi::Function::FromTyped([&](const ObjectRef &node) -> ObjectRef {
          const auto *bind = node.as<BindNode>();
          auto it = replacements.find(bind->var);
          return it == replacements.end() ? node : it->second;
        }),
        Array<String>{"tirx.Bind"});
    return DeadBindElim()(shared);
  }

  PrimExpr ConvertScalarExpr(const PrimExpr &expr) {
    class ScalarRemap : public ExprMutator {
    public:
      explicit ScalarRemap(VectorizeParallelToPTOImpl *parent)
          : parent_(parent) {}
      PrimExpr VisitExpr_(const BufferLoadNode *op) final {
        // A scalar index can itself be a read from a view whose stride or
        // origin uses the Parallel coordinate.
        return parent_->ScalarBufferLoad(op->buffer, op->indices);
      }
      PrimExpr VisitExpr_(const VarNode *op) final {
        auto it = parent_->value_map_.find(GetRef<Var>(op));
        if (it != parent_->value_map_.end()) {
          ICHECK(parent_->values_.Lookup(GetRef<Var>(op))->IsScalar());
          return (*it).second;
        }
        if (auto outer = parent_->region_binds_.Get(GetRef<Var>(op)))
          return outer.value();
        return GetRef<PrimExpr>(op);
      }

    private:
      VectorizeParallelToPTOImpl *parent_;
    } remap(this);
    PrimExpr scalar =
        pto_analysis::SubstituteVar(BindChunkToQ(expr), loop_var_.get(),
                                    BindChunkToQ(unit_mapping_.index_expr));
    scalar = analyzer_->Simplify(SubstituteLaneZero(scalar));
    return analyzer_->Simplify(remap(scalar));
  }

  PrimExpr ScalarBufferLoad(const Buffer &buffer,
                            const Array<PrimExpr> &indices) {
    bool remap_metadata = false;
    auto inspect = [&](const PrimExpr &expr) {
      PostOrderVisit(expr, [&](const ObjectRef &node) {
        if (node.as<BufferLoadNode>()) {
          // The nested load's view may depend on the Parallel coordinate even
          // when its logical indices are constant.
          remap_metadata = true;
        } else if (const auto *var = node.as<VarNode>()) {
          remap_metadata |=
              var == loop_var_.get() || value_map_.count(GetRef<Var>(var));
        }
      });
    };
    for (const PrimExpr &shape : buffer->shape)
      inspect(shape);
    for (const PrimExpr &stride : buffer->strides)
      inspect(stride);
    inspect(buffer->elem_offset);
    bool has_non_scalar_index = false;
    for (const PrimExpr &index : indices) {
      PostOrderVisit(index, [&](const ObjectRef &node) {
        if (auto var = node.as<Var>()) {
          if (auto info = values_.Lookup(*var))
            has_non_scalar_index |= !info->IsScalar();
        }
      });
    }
    if (remap_metadata || has_non_scalar_index) {
      // Simplify the complete address before remapping it. A zero stride
      // can make a lane-varying logical index irrelevant to a scalar address.
      for (const Buffer &owner : active_allocations_) {
        if (owner->data.same_as(buffer->data)) {
          Buffer flat = owner.GetFlattenedBuffer();
          // A view origin can contain a pure coordinate Bind. Expand it
          // before selecting the chunk's lane-zero address.
          auto address = pto::ResolveIndexAliases(
              buffer->ElemOffset(indices)[0], bind_env_);
          ICHECK(address.defined());
          PrimExpr offset = ConvertScalarExpr(*address);
          if (flat->dtype != buffer->dtype) {
            // Scalar and continuous accesses keep the view's element units
            // when it reinterprets the allocation.
            PrimExpr extent = analyzer_->Simplify(floordiv(
                GetBufferStorageSizeBytes(flat), buffer->dtype.bytes()));
            auto *view = flat.CopyOnWrite();
            view->dtype = buffer->dtype;
            view->shape = {extent};
            view->elem_offset = make_zero(offset.dtype());
          }
          return BufferLoad(flat,
                            {analyzer_->Simplify(offset - flat->elem_offset)});
        }
      }
    }
    Array<PrimExpr> scalar_indices = indices.Map(
        [&](const PrimExpr &index) { return ConvertScalarExpr(index); });
    return BufferLoad(buffer, scalar_indices);
  }

  PrimExpr ConvertUint16Offset(const PrimExpr &expr, Array<Stmt> *pre) {
    const DataType dtype = DataType::UInt(16);
    const DataType vector_dtype = VectorDType(dtype, lanes_);
    if (const auto *integer = expr.as<IntImmNode>()) {
      return make_const(dtype, integer->value);
    }
    if (expr.as<SelectNode>()) {
      return cast(dtype, ConvertScalarExpr(expr));
    }
    if (const auto *var = expr.as<VarNode>()) {
      if (var == loop_var_.get() || var == unit_mapping_.lane_var.get()) {
        PrimExpr base =
            var == loop_var_.get()
                ? BindChunkToQ(SubstituteLaneZero(unit_mapping_.index_expr))
                : make_zero(dtype);
        return EmitBind("offset_vci",
                        Call(vector_dtype, VmiOp("vci"),
                             {cast(dtype, analyzer_->Simplify(base))},
                             {{"size", IntImm(DataType::Int(32), lanes_)}}),
                        pre);
      }
      return cast(dtype, ConvertScalarExpr(expr));
    }
    const PrimExpr *lhs;
    const PrimExpr *rhs;
    std::string operation;
    if (const auto *add = expr.as<AddNode>()) {
      lhs = &add->a;
      rhs = &add->b;
      operation = "vadd";
    } else if (const auto *sub = expr.as<SubNode>()) {
      lhs = &sub->a;
      rhs = &sub->b;
      operation = "vsub";
    } else {
      const auto *mul = expr.as<MulNode>();
      ICHECK(mul) << "unsupported proved uint16 offset node "
                  << expr->GetTypeKey();
      lhs = &mul->a;
      rhs = &mul->b;
      operation = "vmul";
    }
    PrimExpr a = ConvertUint16Offset(*lhs, pre);
    PrimExpr b = ConvertUint16Offset(*rhs, pre);
    if (a.dtype().lanes() == 1 && b.dtype().lanes() == 1) {
      if (operation == "vadd") {
        return a + b;
      }
      if (operation == "vsub") {
        return a - b;
      }
      return a * b;
    }
    return EmitBind("offset",
                    Call(vector_dtype, VmiOp(operation),
                         {BroadcastToLanes("offset_a", a, pre),
                          BroadcastToLanes("offset_b", b, pre), active_mask_}),
                    pre);
  }

  struct IndexedOperands {
    PrimExpr pointer;
    PrimExpr base;
    PrimExpr offsets;
  };

  IndexedOperands LowerIndexed(const pto_analysis::MemoryAccess &access,
                               Array<Stmt> *pre) {
    Buffer allocation = pto_analysis::FindAllocationOwner(
        active_allocations_, access.buffer, "VectorizeParallelToPTO");
    pto_analysis::IndexedMemoryOwner owner =
        pto_analysis::DescribeIndexedMemoryOwner(access.buffer, allocation);
    pto_analysis::PtoIndexedAccessPlan plan =
        pto_analysis::PlanPtoIndexedAccess(access, owner, loop_var_,
                                           unit_mapping_, analyzer_,
                                           buffer_versions_, bind_env_);
    PrimExpr base = ConvertScalarExpr(BindChunkToQ(plan.base));
    PrimExpr offset_expr = plan.offsets;
    PrimExpr offsets;
    if (plan.generate_uint16_coordinates) {
      offsets = BroadcastToLanes("offset_brc",
                                 ConvertUint16Offset(offset_expr, pre), pre);
    } else if (pto::IsPtoScalarCoordinate(offset_expr, loop_var_, bind_env_,
                                          unit_mapping_) ||
               ((offset_expr.as<SelectNode>() || offset_expr.as<ModNode>() ||
                 offset_expr.as<MinNode>() || offset_expr.as<MaxNode>()) &&
                !pto::NeedsVmiIndexValue(offset_expr, unit_mapping_,
                                         bind_env_) &&
                pto::IsPtoLaneUniform(offset_expr, loop_var_, unit_mapping_,
                                      bind_env_))) {
      offsets =
          BroadcastToLanes("offset_brc", ConvertScalarExpr(offset_expr), pre);
    } else {
      auto value_plan = Plan(offset_expr);
      offsets = Promote(EmitValue(value_plan, pre), value_plan.result,
                        ValueKind::kVectorVmi, pre, "offset_brc");
    }
    if (offsets.as<BufferLoadNode>())
      offsets = EmitBind("offset_snapshot", offsets, pre);
    // VMI gather and scatter only access memory for active lanes, so tail
    // offsets can be passed directly. PTODSL normalizes the offset carrier.
    Optional<PrimExpr> version_index;
    if (plan.version_index) {
      version_index = ConvertScalarExpr(plan.version_index.value());
    }
    return {pto_analysis::MakeIndexedMemoryDescriptor(
                owner, access.buffer->dtype, access.is_write, version_index,
                plan.descriptor_extent),
            base, offsets};
  }

  bool UsesPointAddressValue(const PrimExpr &expr) {
    bool uses_point = false;
    PostOrderVisit(expr, [&](const ObjectRef &node) {
      if (auto var = node.as<Var>()) {
        auto info = values_.Lookup(*var);
        uses_point |= info && info->IsPoint();
      }
      if (const auto *load = node.as<BufferLoadNode>())
        uses_point |=
            storage_.Kind(load->buffer->data) == ValueKind::kOneLaneVmi;
    });
    return uses_point;
  }

  void ConvertBody(const Stmt &body, Array<Stmt> *out) {
    if (const auto *alloc = body.as<AllocBufferNode>()) {
      ICHECK(storage_.IsPromoted(alloc->buffer->data));
      AllocatePrivateSlot(alloc->buffer, out);
      return;
    }
    if (const auto *seq = body.as<SeqStmtNode>()) {
      for (const auto &s : seq->seq) {
        ConvertBody(s, out);
      }
      return;
    }
    if (const auto *bind = body.as<BindNode>()) {
      // Whitelist is Verify's job; defensive check here.
      Array<Stmt> pre;
      auto plan = Plan(bind->value);
      PrimExpr value;
      if (!plan.result.IsPoint() && address_vars_.count(bind->var) &&
          pto::IsPtoIndexDType(bind->value.dtype()) &&
          pto::IsPtoLaneUniform(bind->value, loop_var_, unit_mapping_,
                                bind_env_) &&
          !UsesPointAddressValue(bind->value)) {
        value = ConvertScalarExpr(bind->value);
        plan.result.kind = ValueKind::kScalar;
      } else {
        value = EmitValue(plan, &pre);
      }
      // Pre-binds first, then the Bind itself.
      for (const auto &s : pre) {
        out->push_back(s);
      }
      Var new_var(bind->var->name_hint, value.dtype());
      bind_env_.Set(bind->var, bind->value); // analysis environment
      value_map_.Set(bind->var, new_var);    // value environment
      values_.Define(bind->var, plan.result.kind);
      out->push_back(Bind(new_var, value));
      return;
    }
    if (const auto *store = body.as<BufferStoreNode>()) {
      // Verify admits only absent or expression-local constant-true predicates.
      // The access is unconditional within the current branch's active mask.
      Array<Stmt> pre;
      auto plan = Plan(store->value);
      if (auto slot = promoted_.Get(store->buffer->data)) {
        // PTODSL needs a loop-carried register to expose the last write of
        // a runtime serial loop. Keep the incoming slot as the inactive
        // operand of vsel even on full chunks when the RHS overwrites it.
        const auto &loops = unit_mapping_.serial_loops;
        const bool carry_overwrite =
            !loops.empty() && !loops.back()->extent.as<IntImmNode>() &&
            !UsesVar(store->value, [&](const VarNode *var) {
              return var == store->buffer->data.get();
            });
        out->push_back(
            StorePrivateSlot(slot.value(), plan, nullptr, carry_overwrite));
        InvalidateFloorReads(store->buffer->data);
        return;
      }
      PrimExpr value = EmitValue(plan, &pre);
      const bool single = unit_mapping_.logical_extent == 1;
      auto access = pto::AnalyzeBufferAccess(store->buffer, store->indices,
                                             /*is_write=*/true, loop_var_,
                                             unit_mapping_, bind_env_);
      InvalidateFloorReads(store->buffer->data);
      // A scalar If still guards a point store. Under a vector branch only
      // the current lane mask can suppress it, even for Parallel(1).
      auto info = plan.result;
      if (single && info.IsScalar() && value.as<BufferLoadNode>() &&
          pto::IsPointFloat(value.dtype())) {
        value = ToPoint(value, &pre);
        info.kind = ValueKind::kOneLaneVmi;
      }
      const bool point_store =
          info.CanUsePointStore(store->value, unit_mapping_.logical_extent,
                                !active_mask_.same_as(mask_var_));
      const int bits = store->buffer->dtype.bits();
      const bool continuous =
          access.pattern == pto::AccessPattern::kContinuous &&
          (!single || point_store ||
           analyzer_->CanProveEqual(floormod(access.start_offset, 256 / bits),
                                    0));
      Stmt write;
      if (continuous ||
          (access.pattern == pto::AccessPattern::kLaneUniform && single &&
           (point_store || is_zero(access.original_offset)))) {
        Array<PrimExpr> starts =
            access.start_indices.Map([&](const PrimExpr &idx) {
              return analyzer_->Simplify(BindChunkToQ(idx, bits));
            });
        PrimExpr address = ScalarBufferLoad(store->buffer, starts);
        if (point_store) {
          value = Promote(value, info, ValueKind::kOneLaneVmi, &pre);
          write = PointStore(address, value);
        } else {
          value = Promote(value, info, ValueKind::kVectorVmi, &pre, "vbrc_val");
          PrimExpr ptr =
              Call(DataType::Handle(), tl::access_ptr(),
                   {address,
                    active_extent_.defined() ? active_extent_
                                             : PrimExpr(Integer(lanes_)),
                    Integer(2)});
          write = Evaluate(Call(DataType::Void(), VmiOp("vstore"),
                                {value, ptr, Integer(0), active_mask_}));
        }
      } else {
        value = Promote(value, info, ValueKind::kVectorVmi, &pre, "vbrc_val");
        IndexedOperands operands = LowerIndexed(access, &pre);
        write = Evaluate(Call(DataType::Void(), VmiOp("vscatter"),
                              {value, operands.pointer, operands.base,
                               operands.offsets, active_mask_}));
      }
      for (const auto &s : pre)
        out->push_back(s);
      out->push_back(write);
      return;
    }
    if (const auto *attr = body.as<AttrStmtNode>()) {
      // Verify guarantees the metadata has no lane-dependent semantics
      // (direct or via bind aliases). Rewrite its Var references through
      // value_map_ so already-converted binds are not left dangling.
      Array<Stmt> stmts;
      // A statement scope: keep the source-bind and value maps scoped with it,
      // so a bind defined inside cannot remap a later sibling's reference.
      ConvertScoped(attr->body, active_mask_, &stmts);
      Stmt inner = SeqStmt::Flatten(stmts);
      // Default to the *original* node. Only PrimExpr metadata is
      // remapped; a non-object Any (int/str atom metadata) must forward
      // unchanged — the old code wrote back a default-constructed (empty)
      // node when the try_cast failed.
      ffi::Any node = attr->node;
      if (auto ne = attr->node.try_cast<ObjectRef>()) {
        if (const auto *pe = ne.value().as<PrimExprNode>()) {
          node = RemapMetadataVars(GetRef<PrimExpr>(pe));
        }
      }
      PrimExpr value = attr->value;
      if (const auto *ve = attr->value.as<PrimExprNode>()) {
        value = RemapMetadataVars(GetRef<PrimExpr>(ve)).as<PrimExpr>().value();
      }
      out->push_back(AttrStmt(node, attr->attr_key, value, inner));
      return;
    }
    if (const auto *eval = body.as<EvaluateNode>()) {
      // Convert the expression with the same machinery so no stale loop
      // variable survives; the whitelist is Verify's job.
      Array<Stmt> pre;
      PrimExpr value = EmitValue(Plan(eval->value), &pre);
      for (const auto &s : pre) {
        out->push_back(s);
      }
      out->push_back(Evaluate(value));
      return;
    }
    if (const auto *loop = body.as<ForNode>()) {
      ConvertSerial(loop, out);
      return;
    }
    if (const auto *ite = body.as<IfThenElseNode>()) {
      ConvertIf(ite, out);
      return;
    }
    LOG(FATAL) << "[VectorizeParallelToPTO] internal error: unsupported "
                  "statement passed Verify: "
               << body->GetTypeKey();
  }

  // Convert one nested statement region (an If arm, an AttrStmt body or a
  // Serial body) with a fixed active mask. The source-bind and value
  // environments are scoped to the region, so a Bind defined inside cannot
  // remap a sibling outside it. Emitted statements and buffer stores are not
  // rolled back, and `tmp_counter_` keeps increasing for the whole unit.
  void ConvertScoped(const Stmt &stmt, const Var &mask, Array<Stmt> *out) {
    Map<Var, PrimExpr> saved_env = bind_env_;
    Map<Var, Var> saved_map = value_map_;
    auto saved_slots = promoted_;
    auto saved_values = values_;
    Var saved_mask = active_mask_;
    // A shared divmod result must dominate both uses under the same mask.
    floor_.available_groups.clear();
    active_mask_ = mask;
    ConvertBody(stmt, out);
    floor_.available_groups.clear();
    active_mask_ = saved_mask;
    bind_env_ = std::move(saved_env);
    value_map_ = std::move(saved_map);
    promoted_ = std::move(saved_slots);
    values_ = std::move(saved_values);
  }

  // Copy a scalar serial shell through and convert only its body. The bounds
  // are copied verbatim: Verify already rejected a negative constant extent and
  // a non-positive or non-constant step, while a runtime extent is the
  // program's own contract, so the source min/extent/step are kept (a zero trip
  // count is an empty shell). The induction variable keeps its original Var:
  // it is lane-uniform, so it needs no value-map entry, and a scalar reference
  // to it survives unchanged. The active mask is preserved: every iteration
  // executes the same lanes.
  void ConvertSerial(const ForNode *loop, Array<Stmt> *out) {
    ICHECK(loop->kind == ForKind::kSerial)
        << "[VectorizeParallelToPTO] internal error: non-serial loop "
           "passed Verify";
    Array<Stmt> inner;
    auto saved = values_;
    values_.Define(loop->loop_var);
    {
      pto_analysis::ScopedPtoLoopBounds loop_bounds(analyzer_,
                                                    GetRef<For>(loop));
      unit_mapping_.serial_loops.push_back(GetRef<For>(loop));
      ConvertScoped(loop->body, active_mask_, &inner);
      unit_mapping_.serial_loops.pop_back();
    }
    values_ = std::move(saved);
    // Keep the shell's step (and annotations): the step only changes the
    // sequence of values the induction variable takes, and the shell stays
    // lane-uniform either way.
    For converted(loop->loop_var, loop->min, loop->extent, ForKind::kSerial,
                  SeqStmt::Flatten(inner), std::nullopt, loop->annotations,
                  loop->step, loop->span);
    out->push_back(GuardEmptySerial(loop, converted));
  }

  // Convert a conditional. The condition is converted once at the original If
  // entry: its temporary Binds (vloads/vci/...) are emitted before any branch
  // store, which is exactly the source entry snapshot even when an arm
  // overwrites the condition's source.
  //
  // A scalar bool condition keeps a scalar IfThenElse; both arms run under the
  // parent active mask. A lane-mask condition narrows the parent into branch
  // masks and the two arms are emitted as flat statements in source order:
  //
  //     M_then = parent & cond
  //     M_else = parent & ~M_then      (only when an else arm exists)
  //
  // Statements after the If continue under the parent mask (restored by
  // ConvertScoped). The root/chunk mask itself is never modified.
  void ConvertIf(const IfThenElseNode *node, Array<Stmt> *out) {
    const Var parent = active_mask_;
    Array<Stmt> pre;
    // A shared condition uses its own one-element mask even when lane 0
    // is inactive. Expand it only at the branch that consumes it.
    auto plan = Plan(node->condition);
    PrimExpr cond = EmitValue(plan, &pre);
    if (plan.result.IsPoint())
      cond = ExpandPredicate(cond, &pre);
    for (const auto &s : pre) {
      out->push_back(s);
    }
    ICHECK(cond.dtype().is_bool())
        << "[VectorizeParallelToPTO] internal error: If condition passed "
           "Verify without a bool dtype: "
        << cond.dtype();
    if (plan.result.IsScalar()) {
      Array<Stmt> then_stmts;
      ConvertScoped(node->then_case, parent, &then_stmts);
      Stmt then_body = SeqStmt::Flatten(then_stmts);
      Optional<Stmt> else_body;
      if (node->else_case.defined()) {
        Array<Stmt> else_stmts;
        ConvertScoped(node->else_case.value(), parent, &else_stmts);
        else_body = SeqStmt::Flatten(else_stmts);
      }
      out->push_back(IfThenElse(cond, then_body, else_body, node->span));
      return;
    }
    // A lane-varying condition: intersect with the parent so a child branch can
    // never activate a lane its parent does not execute.
    DataType mask_ty = DataType::Bool(static_cast<int>(lanes_));
    Var then_mask =
        EmitBind("m_then", Call(mask_ty, VmiOp("vand"), {parent, cond}), out);
    // Both masks are materialised before any branch write, so every store of
    // the conditional uses a mask whose definition dominates it.
    Var else_mask;
    if (node->else_case.defined()) {
      // ~M_then is intersected with the parent: the complement of M_then
      // alone would also activate lanes outside the parent's region.
      Var not_then =
          EmitBind("m_not", Call(mask_ty, VmiOp("vnot"), {then_mask}), out);
      else_mask = EmitBind(
          "m_else", Call(mask_ty, VmiOp("vand"), {parent, not_then}), out);
    }
    Array<Stmt> then_stmts;
    ConvertScoped(node->then_case, then_mask, &then_stmts);
    for (const auto &s : then_stmts) {
      out->push_back(s);
    }
    if (!node->else_case.defined()) {
      return;
    }
    Array<Stmt> else_stmts;
    ConvertScoped(node->else_case.value(), else_mask, &else_stmts);
    for (const auto &s : else_stmts) {
      out->push_back(s);
    }
  }

  // ------------------------------------------------------------------
  // Resolve the source expression once. Emission consumes its plan.
  // ------------------------------------------------------------------
  ValuePlan Plan(const PrimExpr &expr) {
    pto::PtoInverseMapping region;
    region.lanes = lanes_;
    try {
      return pto::AnalyzeValue(
          expr, {values_, loop_var_, in_unit_ ? unit_mapping_ : region,
                 analyzer_, bind_env_, relaxed_minmax_, &storage_});
    } catch (const pto::PtoAnalysisError &err) {
      LOG(FATAL) << "[VectorizeParallelToPTO] " << err.what();
    }
  }

  PrimExpr EmitLoad(const BufferLoadNode *load, const ValuePlan &plan,
                    Array<Stmt> *pre) {
    if (storage_.IsOrdinary(load->buffer)) {
      ICHECK(!load->predicate.defined() ||
             is_one(arith::Analyzer().Simplify(load->predicate.value())));
      ICHECK(!storage_.IsPromoted(load->buffer->data) ||
             promoted_.count(load->buffer->data))
          << "private local outside its allocation scope: "
          << load->buffer->name;
      Buffer slot = promoted_.Get(load->buffer->data).value_or(load->buffer);
      return BufferLoad(slot, {Integer(0)});
    }
    if (!in_unit_)
      return plan.result.IsPoint() ? PointLoad(load, load->indices, pre)
                                   : plan.expr;

    const auto &access = std::get<pto::MemoryAccess>(plan.detail);
    if (access.pattern == pto::AccessPattern::kIndexed) {
      IndexedOperands operands = LowerIndexed(access, pre);
      const bool byte_payload = load->dtype.bits() == 8;
      const DataType result_dtype =
          byte_payload
              ? (load->dtype.is_int() ? DataType::Int(16) : DataType::UInt(16))
              : load->dtype;
      PrimExpr gathered =
          EmitBind("gather",
                   Call(VectorDType(result_dtype, lanes_), VmiOp("vgather"),
                        {operands.pointer, operands.base, operands.offsets,
                         active_mask_},
                        {{"pmode", StringImm("zero")}}),
                   pre);
      if (byte_payload) {
        // Byte gathers zero-extend into B16 even for signed sources. Restore
        // source bits before any user Cast, arithmetic or saved Bind sees it.
        gathered = EmitBind(
            "gather_byte",
            Call(VectorDType(load->dtype, lanes_), VmiOp("vcvt"), {gathered},
                 {{"to_dtype", StringImm(TvmDtypeName(load->dtype))},
                  {"saturate", StringImm("NOSAT")}}),
            pre);
      }
      return gathered;
    }
    const bool wide = plan.result.lane_use() == pto::LaneUse::kVarying;
    Array<PrimExpr> indices;
    const auto &source =
        wide || !plan.op ? access.start_indices : access.indices_after_inverse;
    for (const auto &idx : source)
      indices.push_back(
          analyzer_->Simplify(BindChunkToQ(SubstituteLaneZero(idx))));

    // Leave an ordinary single float load inline until the consumer decides
    // whether it needs a scalar value or a one-element register.
    if (!plan.op)
      return ScalarBufferLoad(load->buffer, indices);
    if (wide) {
      IntImm size(DataType::Int(32), lanes_);
      PrimExpr ptr =
          Call(DataType::Handle(), tl::access_ptr(),
               {ScalarBufferLoad(load->buffer, indices),
                active_extent_.defined() ? active_extent_ : size, Integer(1)});
      return EmitBind(plan.op,
                      Call(VectorDType(load->dtype, lanes_), VmiOp(plan.op),
                           {ptr, Integer(0)}, {{"size", size}}),
                      pre);
    }
    // Scalar loads cannot be masked. Keep each occurrence in its own
    // statement, inside any enclosing scalar guard.
    if (plan.result.IsPoint())
      return PointLoad(load, indices.Map([&](const PrimExpr &index) {
        return ConvertScalarExpr(index);
      }),
                       pre);
    return EmitBind(plan.op, ScalarBufferLoad(load->buffer, indices), pre);
  }

  PrimExpr EmitValue(const ValuePlan &plan, Array<Stmt> *pre) {
    const PrimExpr &expr = plan.expr;
    if (const auto *load = expr.as<BufferLoadNode>())
      return EmitLoad(load, plan, pre);
    if (const auto *var = expr.as<VarNode>()) {
      if (in_unit_) {
        if (auto inner = value_map_.Get(GetRef<Var>(var)))
          return inner.value();
      }
      if (auto outer = region_binds_.Get(GetRef<Var>(var)))
        return outer.value();
      if (!in_unit_)
        return expr;
      if (var == loop_var_.get() || var == lane_var_.get()) {
        // lane_indexed used as a value: explicit vci vector.
        PrimExpr base = analyzer_->Simplify(
            var == lane_var_.get()
                ? make_zero(var->dtype)
                : BindChunkToQ(SubstituteLaneZero(lane_indexed_expr_)));
        return EmitBind(
            "vci",
            Call(VectorDType(var->dtype, lanes_), VmiOp("vci"), {base},
                 {{"size",
                   IntImm(DataType::Int(32), static_cast<int>(lanes_))}}),
            pre);
      }
      return BindChunkToQ(GetRef<PrimExpr>(var));
    }
    if (expr.as<IntImmNode>() || expr.as<FloatImmNode>()) {
      return expr;
    }
    const auto *call = expr.as<CallNode>();
    if (call && call->op.same_as(builtin::if_then_else()))
      return EmitLazyChoice(plan, pre);
    if (plan.args.empty()) {
      ICHECK(call); // The only remaining leaf is infinity().
      return FloatImm(expr.dtype(), std::numeric_limits<double>::infinity());
    }

    const bool minmax = expr.as<MinNode>() || expr.as<MaxNode>();
    auto emit = [&](size_t i) -> PrimExpr {
      PrimExpr value = EmitValue(plan.args[i], pre);
      // A strict Min/Max consumes the same value twice.
      if (minmax && !IsReusableOperand(value))
        return EmitBind(i ? "minmax_b" : "minmax_a", value, pre);
      return value;
    };
    PrimExpr a = emit(0);
    const auto &info = plan.result;
    const auto &lhs = plan.args[0].result;
    if (auto *conversion = std::get_if<pto::CastPlan>(&plan.detail))
      return EmitCast(expr.as<CastNode>(), *conversion,
                      Promote(a, lhs, info.kind, pre), info.Width(lanes_), pre);
    if (call && call->op.same_as(builtin::reinterpret())) {
      if (info.dtype == lhs.dtype)
        return a;
      if (info.IsScalar())
        return Call(info.dtype, call->op, {a}, call->span);
      return ReinterpretVector(a, info.dtype, pre);
    }
    if (plan.args.size() == 1) {
      if (info.IsScalar())
        return call ? PrimExpr(Call(info.dtype, call->op, {a}, call->span))
                    : PrimExpr(Not(a));
      a = Promote(a, lhs, info.kind, pre);
      Array<PrimExpr> args{a};
      if (!info.dtype.is_bool())
        args.push_back(info.IsPoint() ? PointMask() : ComputeMask());
      return EmitBind(plan.op, Call(a.dtype(), VmiOp(plan.op), args), pre);
    }
    PrimExpr b = emit(1);
    const auto &rhs = plan.args[1].result;
    if (plan.args.size() == 3) { // Select or a boolean-to-numeric Cast.
      PrimExpr c = emit(2);
      a = Promote(a, lhs, info.kind, pre);
      return EmitSelect(plan, a, b, c, pre);
    }
    if (info.IsScalar())
      return EmitScalarBinary(plan, a, b);

    // The planner selects the vector/scalar form and any operand exchange.
    // Promote in source order so each additional Bind dominates its uses.
    if (plan.cmp && lhs.dtype.is_bool())
      return BoolCompareToMask(plan, a, b, pre);
    const bool floor = expr.as<FloorDivNode>() || expr.as<FloorModNode>();
    int shift;
    if (floor && is_const_power_of_two_integer(b, &shift)) {
      if (expr.as<FloorDivNode>())
        return EmitBind("floordiv",
                        Call(a.dtype(), VmiOp("vshrs"),
                             {a, IntImm(DataType::Int(16), shift),
                              info.IsPoint() ? PointMask() : ComputeMask()}),
                        pre);
      b = make_const(rhs.dtype, (int64_t{1} << shift) - 1);
      return EmitBinary(plan, a, b, "vand", pre);
    }
    auto result = EmitBinary(plan, a, b, plan.op, pre);
    if (minmax && plan.cmp) {
      // Strict Min/Max selects the original right operand on ties and NaNs.
      return EmitSelect(plan, result, a, b, pre);
    }
    if (in_unit_ && floor && info.lane_use() == pto::LaneUse::kVarying)
      TrackFloorResult(plan.args[0].expr, plan.args[1].expr, result);
    return result;
  }

  PrimExpr EmitCast(const CastNode *cast, const pto::CastPlan &conversion,
                    PrimExpr value, int64_t width, Array<Stmt> *pre) {
    if (const auto *scalar = std::get_if<pto::ScalarCastPlan>(&conversion)) {
      if (scalar->action == pto::ScalarCastAction::kKeepInput)
        return value;
      return Cast(cast->dtype, value, scalar->annotations, cast->span);
    }
    const auto &vector = std::get<pto::VectorCastPlan>(conversion);
    PrimExpr current = value;
    for (const auto &step : vector.steps) {
      ICHECK_EQ(current.dtype().element_of(), step.from)
          << "[VectorizeParallelToPTO] internal error: Cast step expects "
          << step.from << ", got " << current.dtype().element_of();
      if (step.op == pto_analysis::VectorCastOp::kClampToInt8) {
        auto bound = [&](const char *op, int value) {
          return EmitBind(op,
                          Call(current.dtype(), VmiOp(op),
                               {current, IntImm(step.from, value),
                                width == 1 ? PointMask() : ComputeMask()}),
                          pre);
        };
        current = bound("vmaxs", -128);
        current = bound("vmins", 127);
        continue;
      }
      Map<String, ObjectRef> attrs;
      attrs.Set("to_dtype", StringImm(TvmDtypeName(step.to)));
      PrimExpr call;
      if (step.op == pto_analysis::VectorCastOp::kIntegerReinterpret) {
        call = Call(VectorDType(step.to, width), VmiOp("vinterpret_cast"),
                    {current}, attrs);
      } else {
        if (!step.saturate.empty()) {
          attrs.Set("saturate", StringImm(step.saturate));
        }
        if (!step.rounding.empty()) {
          attrs.Set("rounding", StringImm(step.rounding));
        }
        call =
            Call(VectorDType(step.to, width), VmiOp("vcvt"), {current}, attrs);
      }
      current = EmitBind("cast", call, pre);
    }
    // Zero steps is the proven identity; a final type check keeps every
    // multi-step chain honest (source convert once, dtype/VL continuous).
    ICHECK_EQ(current.dtype(), VectorDType(cast->dtype, width))
        << "[VectorizeParallelToPTO] internal error: Cast plan ended at "
        << current.dtype() << ", expected " << VectorDType(cast->dtype, width);
    return current;
  }

  // Keep each arm's loads, arithmetic and promotions in its lazy callback.
  PrimExpr EmitLazyChoice(const ValuePlan &plan, Array<Stmt> *pre) {
    auto cond = EmitValue(plan.args[0], pre);
    auto arm = [&](const ValuePlan &branch) {
      Array<Stmt> defs;
      auto result = EmitValue(branch, &defs);
      result =
          Promote(result, branch.result, plan.result.kind, &defs, "choice_brc");
      for (size_t i = defs.size(); i > 0; --i) {
        auto bind = Downcast<Bind>(defs[i - 1]);
        result = Let(bind->var, bind->value, result);
      }
      return result;
    };
    auto yes = arm(plan.args[1]);
    auto no = arm(plan.args[2]);
    return EmitBind("choice",
                    Call(yes.dtype(), builtin::if_then_else(), {cond, yes, no}),
                    pre);
  }

  // Promotion is monotonic. A register never becomes a scalar, even if
  // its TIR dtype has only one lane. Predicates use a separate expansion.
  PrimExpr Promote(const PrimExpr &value, ValueInfo from, ValueKind to,
                   Array<Stmt> *pre, const char *tag = "brc") {
    if (from.kind == to)
      return value;
    ICHECK(to != ValueKind::kScalar && from.kind != ValueKind::kVectorVmi);
    const int width = to == ValueKind::kOneLaneVmi ? 1 : lanes_;
    if (from.dtype.is_bool()) {
      if (from.IsPoint())
        return ExpandPredicate(value, pre);
      PrimExpr count =
          EmitBind("pcount", Select(value, Integer(width), Integer(0)), pre);
      return EmitBind("cmask",
                      Call(DataType::Bool(width), VmiOp("create_mask"), {count},
                           {{"size", Integer(width)}}),
                      pre);
    }
    if (to == ValueKind::kOneLaneVmi)
      return ToPoint(value, pre);
    return BroadcastToLanes(tag, value, pre, from.kind);
  }

  // A predicate has no direct broadcast. FP16 represents both flag values
  // exactly and fits 128 lanes in one A5 register. An FP32 flag would split
  // that mask across registers and can exhaust VPTO's layout search when
  // combined with masked half-width updates. Only the flag uses this type.
  PrimExpr ExpandPredicate(const PrimExpr &predicate, Array<Stmt> *pre) {
    const auto flag_type = DataType::Float(16);
    PrimExpr one = ToPoint(make_const(flag_type, 1.0), pre);
    PrimExpr zero = ToPoint(make_zero(flag_type), pre);
    PrimExpr flag = EmitBind(
        "flag", Call(flag_type, VmiOp("vsel"), {predicate, one, zero}), pre);
    PrimExpr wide =
        BroadcastToLanes("flag_vl", flag, pre, ValueKind::kOneLaneVmi);
    return EmitBind(
        "predicate",
        Call(DataType::Bool(lanes_), VmiOp("vcmps"),
             {wide, make_zero(flag_type),
              in_unit_ ? active_mask_ : shared_mask_, StringImm("ne")}),
        pre);
  }

  // Boolean EQ/NE must stay in the mask domain.
  PrimExpr BoolCompareToMask(const ValuePlan &plan, const PrimExpr &a,
                             const PrimExpr &b, Array<Stmt> *pre) {
    DataType mask_ty = DataType::Bool(plan.result.Width(lanes_));
    PrimExpr am = Promote(a, plan.args[0].result, plan.result.kind, pre);
    PrimExpr bm = Promote(b, plan.args[1].result, plan.result.kind, pre);
    PrimExpr na = EmitBind("mnot", Call(mask_ty, VmiOp("vnot"), {am}), pre);
    PrimExpr nb = EmitBind("mnot", Call(mask_ty, VmiOp("vnot"), {bm}), pre);
    if (std::string_view(plan.cmp) == "eq") {
      PrimExpr keep =
          EmitBind("vand", Call(mask_ty, VmiOp("vand"), {am, bm}), pre);
      PrimExpr drop =
          EmitBind("vand", Call(mask_ty, VmiOp("vand"), {na, nb}), pre);
      return EmitBind("vor", Call(mask_ty, VmiOp("vor"), {keep, drop}), pre);
    }
    PrimExpr left =
        EmitBind("vand", Call(mask_ty, VmiOp("vand"), {am, nb}), pre);
    PrimExpr right =
        EmitBind("vand", Call(mask_ty, VmiOp("vand"), {na, bm}), pre);
    return EmitBind("vor", Call(mask_ty, VmiOp("vor"), {left, right}), pre);
  }

  // The last two operands are the choice values, including for strict
  // Min/Max where the predicate is synthesized from the same pair.
  PrimExpr EmitSelect(const ValuePlan &plan, const PrimExpr &cond, PrimExpr yes,
                      PrimExpr no, Array<Stmt> *pre) {
    if (plan.result.IsScalar())
      return Select(cond, yes, no);
    auto n = plan.args.size();
    yes = Promote(yes, plan.args[n - 2].result, plan.result.kind, pre);
    no = Promote(no, plan.args[n - 1].result, plan.result.kind, pre);
    return EmitSelectValues(cond, yes, no, pre);
  }

  PrimExpr EmitSelectValues(const PrimExpr &cond, PrimExpr tval, PrimExpr fval,
                            Array<Stmt> *pre) {
    return EmitBind("vsel",
                    Call(tval.dtype(), VmiOp("vsel"), {cond, tval, fval}), pre);
  }

  static bool IsReusableOperand(const PrimExpr &e) {
    return e.as<VarNode>() != nullptr || e.as<IntImmNode>() != nullptr ||
           e.as<FloatImmNode>() != nullptr;
  }

  static PrimExpr EmitScalarBinary(const ValuePlan &plan, const PrimExpr &a,
                                   const PrimExpr &b) {
    const auto &expr = plan.expr;
    if (const auto *call = expr.as<CallNode>())
      return Call(expr.dtype(), call->op, {a, b}, call->span);
    if (plan.cmp)
      return pto::RelationalByName(plan.cmp)->fold(a, b);
    if (expr.as<AndNode>())
      return And(a, b);
    if (expr.as<OrNode>())
      return Or(a, b);
    if (expr.as<MinNode>())
      return Min(a, b);
    if (expr.as<MaxNode>())
      return Max(a, b);
    if (expr.as<AddNode>())
      return a + b;
    if (expr.as<SubNode>())
      return a - b;
    if (expr.as<MulNode>())
      return a * b;
    if (expr.as<DivNode>())
      return div(a, b);
    if (expr.as<FloorDivNode>())
      return floordiv(a, b);
    ICHECK(expr.as<FloorModNode>());
    // Match the Ascend SIMD FloorMod result for a runtime zero divisor.
    auto dtype = a.dtype();
    PrimExpr all_ones =
        dtype.is_uint() ? max_value(dtype) : make_const(dtype, -1);
    return if_then_else(b == make_zero(dtype), all_ones, floormod(a, b));
  }

  Var EmitBinary(const ValuePlan &plan, PrimExpr a, PrimExpr b, const char *op,
                 Array<Stmt> *pre) {
    auto info = plan.result;
    a = Promote(a, plan.args[0].result, plan.OperandKind(0), pre);
    b = Promote(b, plan.args[1].result, plan.OperandKind(1), pre);
    if (plan.form == ValuePlan::Form::kSwapScalarLeft)
      std::swap(a, b);
    if (plan.form == ValuePlan::Form::kScalarShift)
      b = cast(DataType::Int(16), b);
    Array<PrimExpr> args{a, b};
    if (plan.cmp || !info.dtype.is_bool())
      args.push_back(info.IsPoint() ? PointMask() : ComputeMask());
    if (plan.cmp) {
      args.push_back(StringImm(plan.cmp));
      return EmitBind(info.IsPoint() ? "point_cmp" : op,
                      Call(DataType::Bool(info.Width(lanes_)), VmiOp(op), args),
                      pre);
    }
    return EmitBind(op, Call(a.dtype(), VmiOp(op), args), pre);
  }

  // TVM dtype name identical to Python str(dtype) (vmi.py ABI):
  // float32 -> "float32", bfloat16 -> "bfloat16", int8 -> "int8", ...
  static std::string TvmDtypeName(DataType dtype) {
    std::ostringstream os;
    if (dtype.is_bfloat16()) {
      return "bfloat16";
    }
    // The FP8 spellings the PTO dtype parser recognizes; both are the TIR
    // dtype names, not the PTO target names.
    if (dtype.is_float8_e4m3fn()) {
      return "float8_e4m3fn";
    }
    if (dtype.is_float8_e5m2()) {
      return "float8_e5m2";
    }
    if (dtype.is_float()) {
      os << "float" << dtype.bits();
    } else if (dtype.is_int()) {
      os << "int" << dtype.bits();
    } else if (dtype.is_uint()) {
      os << "uint" << dtype.bits();
    } else if (dtype.is_bool()) {
      return "bool";
    } else {
      os << dtype;
    }
    return os.str();
  }

  PrimExpr ReinterpretVector(const PrimExpr &value, DataType dtype,
                             Array<Stmt> *pre) {
    return EmitBind("reinterpret",
                    Call(VectorDType(dtype, value.dtype().lanes()),
                         VmiOp("vinterpret_cast"), {value},
                         {{"to_dtype", StringImm(TvmDtypeName(dtype))}}),
                    pre);
  }

  // A5 can lose the sign of BF16 zero when folding two floating broadcasts.
  // It also cannot broadcast a scalar bitcast of a computed integer. In
  // both cases keep the integer bits until after the broadcast.
  Optional<PrimExpr> BroadcastBits(const PrimExpr &value) const {
    DataType dtype = value.dtype();
    if (!dtype.is_scalar() || !pto::IsFloatFamily(dtype))
      return std::nullopt;
    if (const auto *imm = value.as<FloatImmNode>()) {
      if (dtype.is_bfloat16() && imm->value == 0.0)
        return IntImm(DataType::Int(16), std::signbit(imm->value) ? -32768 : 0);
    }
    if (const auto *call = value.as<CallNode>()) {
      if (call->op.same_as(builtin::reinterpret()) && call->args.size() == 1 &&
          call->annotations.empty()) {
        DataType from = call->args[0].dtype();
        if (from.is_scalar() && from.bits() == dtype.bits()) {
          if (from.is_int() || from.is_uint())
            return call->args[0];
          // Same-width FP16/BF16 views do not change the saved bits.
          return BroadcastBits(call->args[0]);
        }
      }
    }
    if (const auto *var = value.as<VarNode>())
      return saved_bits_.Get(GetRef<Var>(var));
    if (const auto *load = value.as<BufferLoadNode>()) {
      // A scalar slot can be reassigned. Read its current bits at the use
      // instead of replaying a previous store's right-hand side.
      if (bit_slots_.count(load->buffer->data.get()))
        return reinterpret(DataType::Int(dtype.bits()), value);
    }
    return std::nullopt;
  }

  // vbrc accepts both a native scalar and a register. A one-element
  // register requires group=1 to replicate its only valid element.
  PrimExpr BroadcastToLanes(const char *tag, const PrimExpr &scalar,
                            Array<Stmt> *pre,
                            ValueKind source = ValueKind::kScalar) {
    if (scalar.dtype().lanes() != 1) {
      ICHECK_EQ(scalar.dtype().lanes(), lanes_);
      return scalar;
    }
    if (source == ValueKind::kScalar) {
      if (auto bits = BroadcastBits(scalar)) {
        PrimExpr raw = BroadcastToLanes(tag, bits.value(), pre);
        return ReinterpretVector(raw, scalar.dtype(), pre);
      }
    }
    Map<String, ObjectRef> attrs{{"size", Integer(lanes_)}};
    if (source == ValueKind::kOneLaneVmi)
      attrs.Set("group", Integer(1));
    return EmitBind(tag,
                    Call(VectorDType(scalar.dtype(), lanes_), VmiOp("vbrc"),
                         {scalar}, attrs),
                    pre);
  }

  Var EmitBind(const std::string &name, const PrimExpr &value,
               Array<Stmt> *pre) {
    Var result(name + "_" + std::to_string(tmp_counter_++), value.dtype());
    pre->push_back(Bind(result, value));
    return result;
  }

  pto::ParallelStorageQuery storage_;
  Map<Var, int64_t> local_registers_;
  Map<Var, Buffer> promoted_;
  Map<Var, Var> region_binds_;
  Map<Var, PrimExpr> saved_bits_;
  std::set<const VarNode *> bit_slots_;
  arith::Analyzer analyzer_storage_;
  arith::Analyzer *analyzer_ = &analyzer_storage_;
  std::unordered_map<For, pto_analysis::PtoInverseMapping, ObjectPtrHash,
                     ObjectPtrEqual>
      unit_mappings_;
  bool in_region_ = false;
  bool in_unit_ = false;
  std::optional<Var> point_mask_;
  pto::ValueScope values_;
  Optional<Var> region_mask_; // Outer conditional, independent of chunk tails.
  Var shared_mask_;           // one full mask per VF, shared by all units

  // Per-unit state.
  Var loop_var_;
  Var chunk_var_;      // real emitted loop var (q)
  Var chunk_analysis_; // analysis placeholder from the inverse mapping
  Var lane_var_;       // analysis placeholder; never escapes
  PrimExpr lane_indexed_expr_;
  // Inverse mapping of the current unit, including the kept axis of 2D nests.
  pto_analysis::PtoInverseMapping unit_mapping_;
  int64_t lanes_ = 0;
  int64_t nchunks_ = 0;
  Var mask_var_;
  PrimExpr active_extent_;
  /*! The mask of the statement region currently being converted: the unit's
   * root chunk/tail mask, narrowed by every enclosing lane-varying
   * conditional. Restored on every branch/shell exit. */
  Var active_mask_;
  /*! Per-unit scalar buffer holding `remaining` for a non-divisible
   * extent (invalid for divisible units). */
  tirx::Buffer remaining_buffer_{};
  bool relaxed_minmax_ = true;
  int tmp_counter_ = 0;
  BufferVersionMap buffer_versions_;
  Map<Var, PrimExpr> bind_env_; // analysis env: original var -> def expr
  std::unordered_set<Var, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>
      address_vars_;
  Map<Var, Var> value_map_; // value env: original var -> converted var
  std::vector<Buffer> active_allocations_;
  FloorDivModState floor_;
};

} // namespace

namespace transform {

tvm::transform::Pass VectorizeParallelToPTO() {
  auto pass_func = [](PrimFunc f, const IRModule &m,
                      const tvm::transform::PassContext &ctx) {
    auto target = f->GetAttr<Target>(tvm::attr::kTarget);
    if (!target.defined() || !TargetIsPTO(target.value())) {
      return f;
    }
    const bool relaxed_minmax =
        ctx->GetConfig<Bool>("tl.pto.relaxed_minmax", Bool(true)).value();
    return VectorizeParallelToPTOImpl::Substitute(std::move(f), relaxed_minmax);
  };
  return tvm::tirx::transform::CreatePrimFuncPass(
      pass_func, 0, "tl.VectorizeParallelToPTO", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.VectorizeParallelToPTO",
                        VectorizeParallelToPTO);
}

} // namespace transform

} // namespace tl
} // namespace tvm
