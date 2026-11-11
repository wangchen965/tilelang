/*!
 * \file parallel_to_pto_utils.h
 * \brief Shared read-only analysis helpers for PTO Parallel vectorization.
 *
 * VerifyParallelToPTO consumes these helpers to check the input contract;
 * VectorizeParallelToPTO re-runs the same analysis to build its VMI code.
 * Keeping one implementation guarantees the two passes classify the same
 * access identically.
 */

#ifndef TVM_TL_ASCEND_TRANSFORM_PARALLEL_TO_PTO_UTILS_H_
#define TVM_TL_ASCEND_TRANSFORM_PARALLEL_TO_PTO_UTILS_H_

#include "support/check.h"
#include <tvm/arith/analyzer.h>
#include <tvm/arith/iter_affine_map.h>
#include <tvm/tirx/buffer.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt.h>

#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_set>
#include <variant>
#include <vector>

#include "../../layout/layout.h"
#include "../../op/builtin.h"
#include "../target_utils.h"
#include "ascend/layout/pto_index_analysis.h"
#include "ascend/layout/pto_parallel_layout.h"
#include "ascend/pto_parallel_storage.h"

namespace tvm {
namespace tl {

using namespace tirx;
using ffi::Array;
using ffi::GetRef;
using ffi::Map;
using ffi::ObjectRef;
using ffi::Optional;

namespace pto {

/*! Scope the analyzer to a For body, including symbolic min and extent. */
class ScopedPtoLoopBounds {
public:
  ScopedPtoLoopBounds(arith::Analyzer *&analyzer, const For &loop);
  ~ScopedPtoLoopBounds();

private:
  arith::Analyzer *&active_;
  arith::Analyzer *outer_;
  std::unique_ptr<arith::Analyzer> inner_;
  With<arith::ConstraintContext> constraints_;
};

/*! Explicit legacy SIMD instructions already operate on vector blocks.
 * Their containing Parallel nest retains its pre-VMI treatment. */
bool UsesExplicitSIMD(const Stmt &stmt);
bool IsExplicitSIMDCall(const PrimExpr &expr);
bool IsVmiCall(const PrimExpr &expr);

/*!
 * \brief Classification of one buffer access against the lane mapping.
 *
 * The classification describes how the
 * *address* varies over lanes/chunk, not the loaded data.
 */
enum class AccessPattern {
  kUnknown = 0,
  /*! Address = start + lane for lane in [0, L): continuous vector. */
  kContinuous,
  /*! Address independent of lane at the current program point. */
  kLaneUniform,
  kIndexed,
};

/*!
 * \brief Result of the shared single-access analysis.
 *
 * Verify consumes pattern legality; Vectorize additionally consumes the
 * start indices/offset to build tl.access_ptr.
 */
struct MemoryAccess {
  Buffer buffer;
  bool is_write = false;

  /*! Source element offset; convert at the current source program point. */
  PrimExpr original_offset;
  PrimExpr start_offset;
  Array<PrimExpr> indices_after_inverse;
  /*! Unflattened source indices, preserving explicit casts. */
  Array<PrimExpr> source_indices;
  /*! indices with lane bound to 0: the start element of this vector access.
   */
  Array<PrimExpr> start_indices;
  // Lane ownership follows the source offset even when its operands force
  // an indexed instruction. Pure coordinates impose no register requirement.
  AccessPattern logical_pattern = AccessPattern::kUnknown;
  ValueKind index_operand_kind = ValueKind::kScalar;

  bool IsLogicallyIndexed(bool point_store) const {
    return logical_pattern == AccessPattern::kIndexed ||
           (is_write && !point_store &&
            logical_pattern == AccessPattern::kLaneUniform);
  }
  bool RequiresIndexedInstruction(bool point_store = false) const {
    return index_operand_kind == ValueKind::kVectorVmi ||
           IsLogicallyIndexed(point_store);
  }
  void CheckIndexedDType() const;
};

// PtoAnalysisError, SubstituteVar, ResolveIndexAliases and
// IsSupportedAddressExpr live in pto_index_analysis.h (included above) so
// PTO lane-layout planning and the consumers here share one implementation.

/*!
 * \brief The inverse lane mapping of a 1D PTO parallel loop.
 *
 * For a 1D loop of extent E with lanes L (E % L == 0): the fragment is
 * forward_thread = i % L, forward_index = [i // L]. Its inverse recovers
 *   i = p * L + lane
 * where p is the per-lane chunk position.
 */
struct PtoInverseMapping {
  std::set<const VarNode *> private_indices;
  // Coordinate Binds eligible for lane-zero remapping. Inputs to VMI
  // operations in an offset retain their original compute width.
  std::unordered_set<Var, ffi::ObjectPtrHash, ffi::ObjectPtrEqual> address_vars;
  // Logical widths of VMI-backed locals and their region-level Bind aliases.
  // A one-lane register is uniform but cannot supply a scalar address.
  Map<Var, int64_t> vmi_registers;
  // Inner serial loop ranges constrain address classification within the unit.
  Array<For> serial_loops;

  Optional<Var> SerialVar() const {
    return is_2d ? Optional<Var>(select_inner ? outer_var : inner_var)
                 : std::nullopt;
  }
  int64_t SerialExtent() const {
    return is_2d ? (select_inner ? outer_extent : inner_extent) : 0;
  }

  /*! Lane variable of the enclosing SIMD_VF (analysis placeholder). */
  Var lane_var;
  /*! Chunk position variable (per-lane column index). */
  Var chunk_var;
  int64_t lanes = 0;
  /*! Logical extent E of the vectorized dimension (the original loop
   * extent, without padding). */
  int64_t logical_extent = 0;
  /*! Padded extent P = ceil(E / L) * L of the fragment input space on the
   * vectorized dimension. E == P for divisible extents. */
  int64_t padded_extent = 0;
  /*! Chunk count Q = P / L — the per-row chunk range of the vectorized
   * dimension (never the global position K*Q). */
  int64_t chunk_count = 0;
  /*! Tail lanes E % L (0 when E is divisible by L). */
  int64_t tail_lanes = 0;
  /*! Inverse expression of the vectorized coordinate:
   * logical index = chunk * L + lane. */
  PrimExpr index_expr;

  // ------------------------------------------------------------------
  // 2D units. A 2D unit is a two-layer adjacent
  // Parallel nest; the layout annotation sits on the outermost For and
  // the Fragment input coordinates stay (i, j) regardless of which
  // dimension is vectorized.
  // ------------------------------------------------------------------
  /*! True when the unit is a 2D nest. */
  bool is_2d = false;
  void BindDomain(arith::Analyzer *analyzer) const;
  /*! Original loop vars of the nest (i = outer, j = inner). */
  Var outer_var;
  Var inner_var;
  /*! Extents of the two iterations (i and j). */
  int64_t outer_extent = 0;
  int64_t inner_extent = 0;
  /*! Vectorized dimension: true selects the inner (j) dim. */
  bool select_inner = true;

  /*! Number of active logical lanes in the given per-row chunk. */
  PrimExpr ActiveLanes(const PrimExpr &chunk) const;

  /*! The loop variable substituted into addresses (the vectorized one). */
  const VarNode *vector_var() const {
    if (!is_2d) {
      return nullptr; // 1D: the caller passes the single loop var
    }
    return select_inner ? inner_var.get() : outer_var.get();
  }
  /*! The loop variable kept as a serial loop (2D only). */
  const VarNode *serial_var() const {
    if (!is_2d) {
      return nullptr;
    }
    return select_inner ? outer_var.get() : inner_var.get();
  }
};

/*! Invert the pto_parallel_loop_layout fragment of a Parallel unit.
 * Accepts a 1D Parallel For, or the outermost For of a two-layer adjacent
 * Parallel nest (2D). Throws PtoAnalysisError when the fragment is
 * missing, has an unsupported shape, or cannot be inverted. */
PtoInverseMapping InvertPtoLaneLayout(const For &loop);

/*! Collect address dependencies and separate indices written by this unit
 * from registers captured from the VF. The caller adds visible Bind aliases. */
void SetPtoIndexStorage(PtoInverseMapping *mapping, const For &unit,
                        const Map<Var, int64_t> &local_registers);

/*! Compact slot before RewriteAscendBufferVersionLayout inserts padding.
 * Bit units allow an access through a view with a different element width. */
struct PtoPaddedVersionSlot {
  PrimExpr origin_bits;
  PrimExpr size_bits;
  PrimExpr OffsetBits(const PrimExpr &bit_offset) const {
    return indexmod(bit_offset - origin_bits, size_bits);
  }
};

std::optional<PtoPaddedVersionSlot>
GetPtoPaddedVersionSlot(const Var &data, const std::vector<Buffer> &allocations,
                        const Map<Var, int> &buffer_versions,
                        arith::Analyzer *analyzer);

/*! Prove that a continuous UB store starts at a 32-byte boundary and
 * its descriptor fits within one padded version slot. */
const char *PtoContinuousStoreAlignmentError(
    const MemoryAccess &access, const PtoInverseMapping &mapping,
    const Map<Var, PrimExpr> &bind_env, const std::vector<Buffer> &allocations,
    const Map<Var, int> &buffer_versions, arith::Analyzer *analyzer,
    const Var &loop_var);

/*! The existing allocation described by an indexed access. Resolving an owner
 * does not allocate, copy or initialize storage. */
struct IndexedMemoryOwner {
  Buffer buffer;
  PrimExpr origin;
  PrimExpr extent; // Counted in access elements, including for a packed owner.
};

/*! Shared UB descriptor primitives for the explicit VMI legalization path. */
void ValidateUbBuffer(const Buffer &buffer, const std::string &op_name,
                      const Span &span);
Array<PrimExpr> BufferZeros(const Buffer &buffer);
std::string BufferContext(const Buffer &buffer);
PrimExpr MakeDescriptor(const Buffer &buffer, const Array<PrimExpr> &starts,
                        const PrimExpr &extent, int rw_mask);
bool RepresentableInInt64(arith::Analyzer *analyzer, const PrimExpr &value);
PrimExpr WidenToInt64(const PrimExpr &value);

struct ExpressionStabilityScan {
  bool has_load = false;
  bool has_call = false;
  std::string first_unstable_type;
};

bool StableIndexedAddressNode(const ObjectRef &node);
ExpressionStabilityScan
ScanExpressionStability(const PrimExpr &expr,
                        bool (*is_stable)(const ObjectRef &));

/*! Prove the physical owner's tight layout and stable capacity. */
IndexedMemoryOwner CheckIndexedAllocationStorage(arith::Analyzer *analyzer,
                                                 const Buffer &owner,
                                                 const std::string &op_name,
                                                 const Span &span);

/*! Convert a checked allocation capacity to whole byte-addressable access
 * elements. The allocation may itself use packed FP4 storage. */
PrimExpr ConvertIndexedCapacity(arith::Analyzer *analyzer,
                                const PrimExpr &extent, DataType owner_dtype,
                                DataType access_dtype,
                                const std::string &context, const Span &span);

/*! Prove a dtype-changing view lies within the allocation. */
void CheckIndexedTypedView(arith::Analyzer *analyzer, const Buffer &view,
                           const Buffer &owner, const PrimExpr &typed_extent,
                           const std::string &op_name, const Span &span,
                           bool allow_strided = false);

/*! Find the unique active allocation sharing the source buffer's data Var. */
Buffer FindAllocationOwner(const std::vector<Buffer> &active_allocations,
                           const Buffer &source, const std::string &op_name,
                           const Span &span = Span());

/*! Check that an allocation can describe the indexed Parallel access in view
 * elements. */
IndexedMemoryOwner CheckIndexedMemoryOwner(const Buffer &source,
                                           const Buffer &owner,
                                           arith::Analyzer *analyzer,
                                           const std::string &context,
                                           const Span &span = Span());

/*! Reconstruct the current owner's origin and capacity after Verify. The
 * descriptor uses allocation-time shape Vars, regardless of analyzer facts at
 * the access. Vectorize recomputes the offset encoding from those lexical facts
 * while reusing Verify's owner storage proof across LegalizeParallelToPTO. */
IndexedMemoryOwner DescribeIndexedMemoryOwner(const Buffer &source,
                                              const Buffer &owner);

/*! Build a whole-owner may-access descriptor. Scatter does not assert dense or
 * unconditional write coverage through this descriptor. */
PrimExpr MakeIndexedMemoryDescriptor(const IndexedMemoryOwner &owner,
                                     DataType access_dtype, bool is_write,
                                     const Optional<PrimExpr> &version = {},
                                     const Optional<PrimExpr> &extent = {});

/*! Scalar instruction base and vector element offsets. Computed coordinates
 * may reference the mapping's chunk or lane variables. Loaded indices retain
 * their source expressions. */
struct PtoIndexedAccessPlan {
  PrimExpr base;
  PrimExpr offsets;
  /*! Address offsets are relative to this physical version slot, when present.
   */
  Optional<PrimExpr> version_index;
  PrimExpr descriptor_extent;
  bool generate_uint16_coordinates = false;
};

/*! Select a legal scalar base and vector offset encoding for layout
 * inference, Verify and Vectorize without rewriting source indices or
 * evaluating saved loads again. */
PtoIndexedAccessPlan
PlanPtoIndexedAccess(const MemoryAccess &access,
                     const IndexedMemoryOwner &owner, const ValueContext &ctx,
                     const Map<Var, int> &buffer_versions = {});

/*! Check whether a dtype is supported by the unified element
 * addressing convention: the buffer element dtype itself must not carry
 * vector lanes and must not be a packed sub-byte type (FP4 etc.).
 *
 * E4M3FN and E5M2 are supported element types; the other FP8 variants
 * (float8_e4m3 with its own TIR dtype, E8M0, FNUZ, HiF8) are not, even
 * where the PTO codegen would map them to the same target type — only the
 * two dtypes listed in IsSupportedFloat8 take part in the FP8 conversion
 * matrix. */
bool IsSupportedElementDType(DataType dtype);

/*! The two FP8 element types the conversion matrix supports: float8_e4m3fn and
 * float8_e5m2. Deliberately narrower than the codegen's FP8 name mapping:
 * admitting a type here means its conversion directions were validated, not
 * just that a target name exists. */
bool IsSupportedFloat8(DataType dtype);
bool IsSupportedScalarDType(DataType dtype);
const char *GetPtoUnaryOp(const Call &call);
bool CheckPtoValueCall(const Call &call);

// Scalar and VMI conversion matrices are distinct even for width one.
enum class CastValueKind {
  kScalar,
  kVectorVmi,
};

/*! Per-Cast planning context.  `logical_lanes` is validation information
 * only; `value_kind` is the dispatch key. */
struct CastContext {
  CastValueKind value_kind = CastValueKind::kScalar;
  int64_t logical_lanes = 1;
};

/*! Scalar value-Cast plan: either keep the input (identity) or rebuild an
 * ordinary scalar Cast with the validated annotations and the original span.
 * No new scalar rounding/saturation mode is introduced. */
enum class ScalarCastAction {
  kKeepInput,
  kRebuildCast,
};

struct ScalarCastPlan {
  ScalarCastAction action = ScalarCastAction::kKeepInput;
  /*! Validated annotations to carry onto the rebuilt Cast (the same shape as
   * CastNode::annotations).  Attributes that are proven to match the
   * existing scalar lowering are normalized away, so this map is empty for
   * the currently admitted directions. */
  ffi::Map<ffi::String, ffi::Any> annotations;
};

/*! One ordered vector conversion action. */
enum class VectorCastOp {
  /*! Same-sign widening: one logical vcvt. */
  kIntegerExtend,
  /*! Same-width signedness change / source-sign re-view: one
   * vinterpret_cast. */
  kIntegerReinterpret,
  /*! Integer narrowing with the specified saturation mode. */
  kIntegerTruncate,
  /*! Clamp a signed halfword to the signed byte range before truncation. */
  kClampToInt8,
  /*! Conversion to or from a floating-point type;
   * empty options still mean a conversion, never a no-op. */
  kNonIntegerConvert,
};

struct VectorCastStep {
  VectorCastOp op = VectorCastOp::kIntegerExtend;
  DataType from; // element type consumed by this step
  DataType to;   // element type produced by this step
  /*! PTODSL rounding annotation value, e.g. "R"; empty when N/A. */
  std::string rounding;
  /*! PTODSL saturate annotation value, e.g. "NOSAT"; empty when N/A. */
  std::string saturate;
};

struct VectorCastPlan {
  /*! Ordered actions; an empty list is a proven identity (no conversion).
   * A non-empty list still may be a single real conversion with empty
   * options (that is not an identity). */
  std::vector<VectorCastStep> steps;
};

using CastPlan = std::variant<ScalarCastPlan, VectorCastPlan>;

// Maps a frontend boolean-combine op name (tirx./tir.bitwise_{and,or,not}
// or tir.{And,Or,Not}) to the PTODSL bitwise vector op whose mask register
// overload implements the boolean combine ("vand"/"vor"/"vnot"); returns
// nullptr for any other name.
const char *MaskLogicVmiOpName(const std::string &tir_op_name);

// The tirx.* unary math ops with a VMI mapping (fabs/exp/log/sqrt):
// returns the VMI op name, or nullptr for any other name.
const char *VectorUnaryVmiOpName(const std::string &tirx_op_name);

/*! Operation-level type support for the vector arithmetic emitted
 * here. VMI vmul only supports i16/i32/f16/bf16/f32
 * elements; vadd/vsub additionally allow i8; vdiv admits f16/f32 only.
 * Unsupported combinations are rejected instead of synthesizing
 * widening chains. */
bool IsSupportedVectorUnaryOp(const std::string &tirx_op, DataType dtype);
bool IsSupportedVectorBinaryOp(const std::string &vmi_op, DataType dtype);
bool ContainsRuntimeValue(const PrimExpr &expr);
bool IsFloatFamily(DataType dtype);

/*! TIR calls with PTO Parallel bitwise or bit-preserving lowering. */
enum class PtoBitOp {
  kNone,
  kAnd,
  kOr,
  kXor,
  kNot,
  kShiftLeft,
  kShiftRight,
  kReinterpret
};

PtoBitOp GetPtoBitOp(const tirx::Call &call);

// Lane use describes sharing across iterations. A shared value can still
// live in a VMI register and cannot then feed a scalar instruction.
enum class LaneUse { kUniform, kVarying };

struct ValueInfo {
  DataType dtype;
  ValueKind kind = ValueKind::kScalar;

  bool IsScalar() const { return kind == ValueKind::kScalar; }
  bool IsPoint() const { return kind == ValueKind::kOneLaneVmi; }
  // Scalar loads and numeric literals can be promoted to one lane. A point
  // store has no mask, so a conditional write must keep its active mask.
  bool CanUsePointStore(const PrimExpr &value, int64_t extent,
                        bool masked) const {
    if (extent != 1 || masked)
      return false;
    return IsPoint() ||
           (IsScalar() && (value.as<BufferLoadNode>() ||
                           value.as<IntImmNode>() || value.as<FloatImmNode>()));
  }
  LaneUse lane_use() const {
    return kind == ValueKind::kVectorVmi ? LaneUse::kVarying
                                         : LaneUse::kUniform;
  }
  int64_t Width(int64_t lanes) const {
    return lane_use() == LaneUse::kVarying ? lanes : 1;
  }
};

// Validate the scalar input of a vector promotion. Register inputs use
// their own representation, including group=1 for a one-lane value.
void CheckBroadcastDType(DataType dtype, const std::string &context);
void CheckBroadcastValue(ValueInfo info, const char *context);

// Source Var identity is the key, including for aliases with the same name.
// Copies share the persistent map until a definition enters scope.
class ValueScope {
public:
  ValueScope() = default;
  explicit ValueScope(const PrimFunc &func);
  void Define(const Var &var, ValueKind kind = ValueKind::kScalar);
  std::optional<ValueInfo> Lookup(const Var &var) const;
  // Only Bind values carry register kinds in the lexical scope.
  void AddVmiRegisters(PtoInverseMapping *mapping) const;
  // Returns true for a flat definition visible to subsequent statements.
  bool Enter(const Stmt &stmt);

private:
  Map<Var, Integer> kinds_;
};

/*! Infer mutable slots to a fixed point and record their logical widths. */
Map<Var, int64_t> InferPtoLocalRegisters(ParallelStorageQuery &storage,
                                         const SBlock &vf,
                                         const ValueScope &entry,
                                         int64_t lanes);

/*! Local slot widths are fixed for the VF. Only Bind aliases are lexical. */
struct PtoLayoutValues {
  using UnitSet =
      std::unordered_set<For, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>;

  Map<Var, int64_t> locals;
  ValueScope aliases;
  UnitSet lane_dependent_units;

  /*! Identify Parallel roots that communicate through per-lane values. */
  void AnalyzeLaneDependencies(const Stmt &region, int64_t lanes,
                               arith::Analyzer *analyzer);
};

struct ValueContext {
  const ValueScope &values;
  const Var &loop_var;
  const PtoInverseMapping &mapping;
  arith::Analyzer *analyzer;
  const Map<Var, PrimExpr> &bind_env; // Only expand aliases in addresses.
  bool relaxed_minmax;
  const ParallelStorageQuery *storage = nullptr;
  // Layout evaluates two candidates over the same lexical snapshots. Look up
  // only the saved values actually used at this site.
  const ValueScope *bindings = nullptr;
  std::optional<ValueInfo> Lookup(const Var &var) const {
    if (bindings && bind_env.count(var))
      return bindings->Lookup(var);
    return values.Lookup(var);
  }

  bool CanScalarizeIndex(const PrimExpr &expr) const;
  // Decide at the definition site so every consumer sees the emitted width.
  bool IsScalarIndexBind(const Var &var, const PrimExpr &value,
                         ValueInfo info) const;
};

// A plan covers one source expression. Operand plans are kept separate
// from emission so lazy branches can materialize their own temporaries.
struct ValuePlan {
  explicit ValuePlan(const PrimExpr &expr) : expr(expr), result{expr.dtype()} {}
  PrimExpr expr;
  ValueInfo result;
  std::vector<ValuePlan> args;
  const char *op = nullptr;
  const char *cmp = nullptr;
  // Binary instructions normally promote both operands to the result
  // width. Some take a native scalar on the right. Commutative Min/Max
  // can also keep a scalar on the left by exchanging the operands.
  enum class Form { kSameWidth, kScalarRight, kSwapScalarLeft, kScalarShift };
  Form form = Form::kSameWidth;
  ValueKind OperandKind(size_t i) const {
    if (form == Form::kSameWidth)
      return result.kind;
    return i == (form == Form::kSwapScalarLeft ? 0U : 1U) ? ValueKind::kScalar
                                                          : result.kind;
  }

  std::variant<std::monostate, MemoryAccess, CastPlan> detail;
};

struct ValueError : PtoAnalysisError {
  ValueError(const char *category, const std::string &why)
      : PtoAnalysisError(why), category(category) {}
  const char *category;
};

// Analyze source TIR, never a converted Var or an instruction name hint.
// The metadata path permits extra scalar operators and skips the VMI matrix.
ValueKind InferValueKind(const PrimExpr &expr, const ValueContext &ctx);
ValuePlan AnalyzeValue(const PrimExpr &expr, const ValueContext &ctx);
bool IsScalarMetadata(const PrimExpr &expr, const ValueContext &ctx,
                      std::string *reason);
std::optional<CastPlan> CheckValueCast(const CastNode *cast,
                                       const CastContext &context);

bool IsPointFloat(DataType type);
bool IsPointCast(const CastNode *cast);
bool RequiresPointValue(const PrimExpr &expr);
bool UsePointLoad(const Buffer &buffer, int64_t extent);

/*! FP32 to INT32 conversion can produce a one-lane VMI index. */
bool IsPtoFloatToIndex(const PrimExpr &expr);

/*! Whether a region expression needs VMI lowering in the absence of
 * promoted local slots. */
bool NeedsRegionValueLowering(const PrimExpr &expr, const ValueScope &values);

/*! Decide the conversion plan for a value Cast. This is the single admission
 * point for every Cast on the vectorize path; the shared analysis passes
 * an explicit CastContext for both passes.
 *
 * Dispatch is first scalar vs VMI, then integer vs non-integer:
 *  - scalar: identity KeepInput; integer widening/narrowing and the newly
 *    admitted same-width signedness change rebuild an ordinary scalar Cast;
 *    f16/bf16 <-> f32 keep their existing scalar lowering; non-identity FP8,
 *    float<->int and f16<->bf16 stay rejected;
 *  - VMI integer: identity 0 steps; same-width cross-sign one
 *    vinterpret_cast; same-sign widening one vcvt; cross-sign widening
 *    source-sign widen then same-width vinterpret_cast; narrowing one direct
 *    vcvt NOSAT. All 36 supported pairs are represented; no consumer-layout
 *    feasibility is guessed here;
 *  - VMI floating-point conversions select attributes per type pair and
 *    use integer steps where A5 lacks a direct conversion. Logical widths
 *    1, 64, 128 and 256 share the type and attribute matrix.
 *
 * `cast` carries the backend annotations written by the frontend cast
 * helpers (rounding mode, saturation flag, stochastic rbits operand). They
 * are read here — never interpreted by the expression visitors — and an
 * attribute the selected conversion cannot honour is a rejection, not a
 * silently dropped hint. When `reason` is non-null it receives a diagnostic
 * naming the category, source/target types, lanes and the offending option. */
Optional<CastPlan> PlanValueCast(const CastNode *cast,
                                 const CastContext &context,
                                 std::string *reason = nullptr);

/*! Logical direct-reduction plan, independent of physical register width. */
struct PtoDirectReducePlan {
  BufferRegion source;
  BufferRegion destination;
  int source_prefix = 0;
  int destination_prefix = 0;
  int logical_rank = 0;
  int reduction_axis = 0;
  int output_axis = 0;
  int destination_output_axis = 0;
  int64_t reduction_extent = 0;
  int64_t output_extent = 0;
  bool reduce_across_lanes = false;
  bool clear = true;
  std::string operation;
  DataType accumulator_dtype;
};

/*! Whether the call denotes a direct tile reduction. */
bool IsPtoDirectReduce(const Call &call);

/*! Return the checked source and destination for VF address verification.
 * Throws PtoAnalysisError for unsupported calls; does not change IR. VF lanes
 * and lexical structure are checked by VerifyParallelToPTO itself. */
Array<BufferRegion>
CheckPtoDirectReduce(const Call &call, arith::Analyzer *analyzer,
                     const Map<Var, int> &buffer_versions = {});

/*! Build a direct-reduce lowering plan for already verified input.
 * Requires CheckPtoDirectReduce and the VF checks to have succeeded. */
PtoDirectReducePlan
PlanPtoDirectReduce(const Call &call, arith::Analyzer *analyzer,
                    const Map<Var, int> &buffer_versions = {});

/*! Ordinary UB fill plan. Version coordinates remain in destination. */
struct PtoFillPlan {
  BufferRegion destination;
  PrimExpr value;
  int continuous_axis = 0;
  int outer_axis = -1;
  int64_t run_extent = 0;
  int64_t outer_extent = 1;
};

bool IsPtoFill(const Call &call);

/*! Check fill/clear region and value-read bounds. Return the value converted
 * to the destination dtype for ordinary VF expression verification. */
PrimExpr CheckPtoFill(const Call &call, arith::Analyzer *analyzer,
                      const Map<Var, int> &buffer_versions = {});

/*! Build a fill/clear lowering plan for already verified input.
 * Requires CheckPtoFill and the VF checks to have succeeded. */
PtoFillPlan PlanPtoFill(const Call &call, arith::Analyzer *analyzer,
                        const Map<Var, int> &buffer_versions = {});

/*! Result of scanning a SIMD_VF region for parallel units. Shared by
 * Verify and Vectorize so both passes agree on skip/reject/convert
 * decisions. */
struct PtoRegionScan {
  /*! Sequential 1D parallel units found (outermost For of each chain). */
  std::vector<For> units;
  /*! Verify rejects unsupported wrappers such as While or a third
   * parallel layer, even if no convertible units were found. */
  bool has_unsupported_wrapper = false;
  std::string issue;
  /*! Automatic Parallel loops only. Explicit legacy SIMD nests are excluded. */
  bool has_any_parallel = false;
  bool has_direct_reduce = false;
  bool has_fill = false;
  bool has_vmi_op = false;
  bool has_simd_op = false;
  bool has_tile_op_in_expression = false;

  bool NeedsConversion() const {
    if (has_any_parallel || has_direct_reduce)
      return true;
    // In hand-written VMI regions, leave standalone fill/clear to LowerTileOp.
    return has_fill && (!has_vmi_op || has_tile_op_in_expression ||
                        has_unsupported_wrapper);
  }
};

/*! Scan a SIMD_VF region body (the SBlock's body, including any scope
 * AttrStmt wrapper) for parallel units. One implementation shared by
 * Verify and Vectorize. */
PtoRegionScan ScanPtoRegion(const Stmt &region);

/*! Collects the target Vars of the handle-valued `Bind` statements of a
 * statement tree (`q = A.data`, `r = q`, a reinterpret cast, ...). A buffer
 * declared over one of these pointers is a view whose storage the lane analysis
 * cannot follow, so Verify rejects every access to such a view.
 *
 * The pointer origin is deliberately not traced: a handle `BufferLoad` yields a
 * pointer value, not the storage that holds it. */
void CollectHandleBindTargets(const Stmt &stmt, std::set<const VarNode *> *out);

/*!
 * \brief One relational node kind: how to take its operands, its PTODSL compare
 * name, and how to rebuild it when both operands stay scalar.
 *
 * The (node kind, compare name, scalar semantics) triple lives here once so a
 * new relational kind cannot drift between the verifier's whitelist, the
 * vectorizer's dispatch and its lane-uniform fold.
 */
struct RelationalKind {
  /*! \brief Fill a/b (when non-null) with the node's operands, in the node's
   *  own (a, b) order, and report whether \p e is of this kind. */
  bool (*take)(const PrimExpr &e, PrimExpr *a, PrimExpr *b);
  /*! \brief PTODSL compare name: "eq" / "ne" / "lt" / "le" / "gt" / "ge". */
  const char *cmp;
  /*! \brief Rebuild the comparison for two lane-uniform operands. */
  PrimExpr (*fold)(const PrimExpr &a, const PrimExpr &b);
};

/*!
 * \brief Match \p e against the relational table: on a hit fill a/b (either may
 * be null) with the node's operands and return the entry, else return nullptr.
 */
const RelationalKind *MatchRelational(const PrimExpr &e, PrimExpr *a,
                                      PrimExpr *b);

/*!
 * \brief Look the table up by PTODSL compare name; nullptr when unknown.
 */
const RelationalKind *RelationalByName(const char *cmp);
} // namespace pto
} // namespace tl
} // namespace tvm

#endif // TVM_TL_ASCEND_TRANSFORM_PARALLEL_TO_PTO_UTILS_H_
