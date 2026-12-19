//! Shared, model-agnostic engine contract for Paracode local and hosted backends.
//!
//! Compiles with zero GPU/Metal dependencies so the same OpenAI + `/v1/fork_batch`
//! wire format, SSE streaming, opaque prefix handles, lossless suffix drafter, and
//! backend conformance suite work across Apple Silicon, Linux, CUDA, Vulkan, and MLX.

pub mod prefixes;
pub mod protocol;
pub mod server;
pub mod sse;
pub mod suffix;

pub use prefixes::{Prefixes, PREFIX_HEADER};
pub use protocol::{
    normalize_draft_hints, repair_line_number, resolve_reasoning_effort, unix_ts, AdapterSummary,
    BackendError, ChatCompletionRequest, DFlashRecordPayload, DraftSourceMetrics,
    DrafterAdapterInfo, DrafterReloadPayload, EffortPayload, ForkBatchRequest, ForkLaneSpec,
    L2CapsuleSummary, LaneHandle, LastMetrics, LiveSchedulerMetrics, LiveSlotMetric, LoopPayload,
    RawChatMessage, ReasoningEffort, RepairConstraints, RepairFile, RoutingPayload,
    SlotLoopPayload, SpeculativeBreakdown, StopParam, StreamEvent, ThinkLoraScalePayload,
    ToolTraceEntry, VisionPayload, WarmSlotSummary,
};
pub use server::{build_router, BoxFuture, ParaBackend};
pub use suffix::{batch_shared_draft_tails, shared_draft_tail, SuffixDrafter};
