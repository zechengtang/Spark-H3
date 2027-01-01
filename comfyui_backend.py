"""ComfyUI-only Spark backend built on the isolated Spark-H3 kitchen stack.

This module deliberately owns its configuration, runtime state, backend
selection, and attention call.  It never enters the Diffusers/PyTorch Spark
dispatcher.  It shares only low-level landmark mathematics and tensor kernels,
not configuration, planning state, backend selection, or attention dispatch.
"""
from __future__ import annotations

import math
import os
from collections import Counter
from dataclasses import dataclass

import torch


BLOCK_SIZE = 64
_PROFILE_REBLOCK = os.environ.get("SPARK_PROFILE_REBLOCK") == "1"


@dataclass(frozen=True)
class ComfyPackedLayout:
    permutation: torch.Tensor
    inverse_permutation: torch.Tensor
    grid: tuple[int, int, int]
    video_tokens: int
    sequence_length: int
    video_positions: torch.Tensor
    video_start: int | None = None
    role_sizes: tuple[int, int] | None = None
    role_grids: tuple[tuple[int, int, int], tuple[int, int, int]] | None = None

    def __post_init__(self):
        if self.role_sizes is not None:
            if (len(self.role_sizes) != 2 or min(self.role_sizes) <= 0
                    or sum(self.role_sizes) != self.video_tokens
                    or self.role_grids is None or len(self.role_grids) != 2
                    or any(math.prod(g) != n for g, n in zip(self.role_grids, self.role_sizes))):
                raise ValueError("sep-video requires two nonempty role grids covering the video prefix")

    @property
    def sparse_blocks(self):
        if self.role_sizes is None:
            return self.video_tokens // BLOCK_SIZE
        return sum(n // BLOCK_SIZE for n in self.role_sizes)


@dataclass(frozen=True)
class ComfySparkConfig:
    topk_ratio: float = 0.2
    topk_mode: str = "topk_blocks"
    topk_blocks: int = 228
    tau: float = 1.0
    global_anchor_dtype: str = "float32"
    tail_granularity: str = "query"
    video_tail_mode: str = "dense"
    force_local_blocks: bool | None = None
    landmark_tree_v2_initial_order: str = "flat"
    landmark_tree_v2_children: int | tuple[int, ...] = 16
    landmark_tree_v2_fanout_mode: str = "power_of_two_fanout"
    landmark_tree_v2_final_fanout: int | tuple[int, ...] | None = None
    landmark_tree_v2_root_fanout: int | None = None
    landmark_tree_v2_landmark_mode: str = "midpoint"
    landmark_tree_v2_landmark_count: int = 32
    landmark_tree_v2_midpoint_direction_mode: str = "legacy"
    landmark_tree_v2_aggregation: str = "linear"
    landmark_tree_v2_distance: str = "cosine"
    landmark_tree_v2_mean_mode: str = "raw"
    landmark_tree_v2_moment_mode: str = "raw"
    landmark_tree_v2_order_mode: str = "parent_order"
    landmark_tree_v2_group_size: int | tuple[int, ...] = 1
    landmark_tree_v2_layout_reuse: str = "q_from_k"
    rope_sol_key_ridge_epsilon: float = 1e-3
    route_score: str = "mean"

    def __post_init__(self) -> None:
        if self.route_score not in ("mean", "mean_max"):
            raise ValueError("route_score must be 'mean' or 'mean_max'")
        if self.route_score == "mean_max" and self.landmark_tree_v2_layout_reuse != "independent":
            raise ValueError("mean_max requires independent Q and K layouts")
        if self.topk_mode not in ("topk_ratio", "topk_blocks"):
            raise ValueError("topk_mode must be 'topk_ratio' or 'topk_blocks'")
        if not 0.0 < self.topk_ratio <= 1.0:
            raise ValueError("topk_ratio must lie in (0, 1]")
        if type(self.topk_blocks) is not int or self.topk_blocks < 1:
            raise ValueError("topk_blocks must be a positive integer")
        # Compatibility field for existing workflows; padding was never
        # implemented by this backend. Do not silently accept a no-op mode.
        if self.video_tail_mode != "dense":
            raise ValueError("ComfyUI video_tail_mode only supports 'dense'; 'pad' is not implemented")
        if self.tail_granularity not in ("block", "query"):
            raise ValueError("tail_granularity must be 'block' or 'query'")
        if self.global_anchor_dtype not in ("float32", "bfloat16"):
            raise ValueError("global_anchor_dtype must be 'float32' or 'bfloat16'")
        if self.landmark_tree_v2_midpoint_direction_mode == "fused":
            raise ValueError(
                "landmark_tree_v2_midpoint_direction_mode='fused' is disabled; "
                "Spark is fixed to 'legacy'"
            )
        if self.landmark_tree_v2_midpoint_direction_mode != "legacy":
            raise ValueError("landmark_tree_v2_midpoint_direction_mode must be 'legacy'")
        if self.landmark_tree_v2_layout_reuse not in ("independent", "q_from_k"):
            raise ValueError(
                "landmark_tree_v2_layout_reuse must be 'independent' or 'q_from_k'"
            )
        if self.force_local_blocks is not None and type(self.force_local_blocks) is not bool:
            raise ValueError("force_local_blocks must be bool or None")


class ComfySparkController:
    def __init__(self, config: ComfySparkConfig):
        self.config = config
        self.reblock_enabled = True
        self.reweight_enabled = True
        self.direct_output = False
        self.reblock_reuse_layers = 1
        self.reblock_reuse_start_layer = 1
        self.reset()

    def reset(self) -> None:
        self.evaluation_index = -1
        self.counts = Counter()
        self.backend = None
        self.rope_sol_key_clustering_static = {}
        self.landmark_reblock_hierarchy = None
        self.last_reblock = None
        self.role_controllers = {}
        self.reblock_profile = []
        self.output_in_original_layout = False


def _topk_ratio(controller: ComfySparkController, layout: ComfyPackedLayout) -> float:
    candidate_blocks = layout.sparse_blocks
    if controller.config.topk_mode == "topk_blocks":
        return (
            min(controller.config.topk_blocks, candidate_blocks) / candidate_blocks
            if candidate_blocks else 1.0
        )
    return controller.config.topk_ratio


def _profile_begin(controller: ComfySparkController, name: str):
    if not _PROFILE_REBLOCK:
        return None
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    return name, start, end


def _profile_end(controller: ComfySparkController, sample) -> None:
    if sample is None:
        return
    name, start, end = sample
    end.record()
    controller.reblock_profile.append((name, start, end))


def reblock_profile_summary(controller: ComfySparkController, *, clear: bool = True):
    samples = controller.reblock_profile
    if not samples:
        return None
    torch.cuda.synchronize()
    durations = {}
    for name, start, end in samples:
        durations.setdefault(name, []).append(start.elapsed_time(end))
    if clear:
        controller.reblock_profile = []
    return {
        name: {
            "total_ms": sum(values),
            "calls": len(values),
            "mean_ms": sum(values) / len(values),
            "median_ms": sorted(values)[len(values) // 2],
            "max_ms": max(values),
        }
        for name, values in durations.items()
    }


@torch.no_grad()
def comfy_kitchen_spark_attention(
    controller: ComfySparkController,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    layout: ComfyPackedLayout,
    layer: int,
) -> torch.Tensor:
    """Execute ComfyUI Spark directly through spark-h3-kitchen, without fallback."""

    if q.dtype != torch.bfloat16 or q.shape[-1] != 128:
        raise RuntimeError("ComfyUI Spark requires contiguous BF16 BTHD tensors with head_dim=128")
    if q.shape != k.shape or q.shape != v.shape:
        raise RuntimeError("ComfyUI Spark requires matching Q/K/V shapes")
    if not q.is_contiguous() or not k.is_contiguous() or not v.is_contiguous():
        raise RuntimeError("ComfyUI Spark requires contiguous Q/K/V")

    if not controller.reblock_enabled and layout.role_sizes is None:
        query_permutation = query_inverse = key_permutation = None
    else:
        try:
            from .comfyui_reblock_plan import build_comfy_reblock_permutations
        except ImportError:  # standalone source-tree tests
            from comfyui_reblock_plan import build_comfy_reblock_permutations

        reuse = int(controller.reblock_reuse_layers)
        start = int(controller.reblock_reuse_start_layer)
        group = (layer - start) // reuse if reuse > 1 and layer >= start else None
        key = (controller.evaluation_index, group, layout.video_tokens, layout.role_sizes)
        group_start = start + group * reuse if group is not None else layer
        cached = controller.last_reblock
        if group is not None and layer != group_start and cached is not None and cached[0] == key:
            query_permutation, query_inverse, key_permutation, hierarchy = cached[1]
            controller.landmark_reblock_hierarchy = hierarchy
            controller.counts["reblock_reuse_calls"] += 1
        else:
            sample = _profile_begin(controller, "reblock_permutation_build_total")
            query_permutation, query_inverse, key_permutation, _ = (
                build_comfy_reblock_permutations(controller, q, k, layout)
            )
            _profile_end(controller, sample)
            if group is not None:
                controller.last_reblock = (
                    key,
                    (
                        query_permutation,
                        query_inverse,
                        key_permutation,
                        controller.landmark_reblock_hierarchy,
                    ),
                )

    try:
        from spark_h3_kitchen.backends.cuda import spark_attn
    except (ImportError, OSError) as error:
        raise RuntimeError("ComfyUI Spark requires the spark-h3-kitchen extension") from error

    blocks = math.ceil(q.shape[1] / BLOCK_SIZE)
    sink_first = layout.sparse_blocks
    # The video tail and all conditioning rows are exact query blocks inside
    # the same Spark kernel. No redundant external dense-SDPA overwrite.
    sample = _profile_begin(controller, "sparse_attention")
    topk_ratio = _topk_ratio(controller, layout)
    direct_output = controller.direct_output and layout.video_start is not None
    extra = {}
    if layout.role_sizes is not None:
        import inspect
        if "query_anchors" not in inspect.signature(spark_attn).parameters:
            raise RuntimeError("sep-video requires rebuilding spark-h3-kitchen with dual-anchor support")
        reference, target = layout.role_sizes
        # Means include each role's true tail tokens and exclude conditioning.
        anchors = torch.stack((
            q[:, :reference].mean(dim=1, dtype=torch.float32),
            q[:, reference:reference + target].mean(dim=1, dtype=torch.float32),
        )).to(dtype=(torch.bfloat16 if controller.config.global_anchor_dtype == "bfloat16"
                     else torch.float32)).contiguous()
        extra.update(query_anchors=anchors, reference_blocks=reference // BLOCK_SIZE)
    if controller.config.route_score == "mean_max":
        if not controller.reblock_enabled:
            raise ValueError("independent-max requires reblocking")
        budget = max(1, round(topk_ratio * sink_first))
        if budget >= sink_first:
            topk_ratio = 1.0
        else:
            import inspect
            if "diag_max" not in inspect.signature(spark_attn).parameters:
                raise RuntimeError(
                    "independent-max requires spark-h3-kitchen build .4 with native diag_max "
                    "support. Reinstall the matching backend or choose independent."
                )
            # Kitchen applies the diagonal correction in its FP16 score
            # workspace between INT8 centroid scoring and native Top-K.
            extra["diag_max"] = True
            controller.counts["independent_max_route_calls"] += 1
    output = spark_attn(
        q,
        k,
        v,
        tail_granularity=controller.config.tail_granularity,
        video_tokens=layout.video_tokens,
        anchor_dtype=(
            torch.bfloat16
            if controller.config.global_anchor_dtype == "bfloat16"
            else torch.float32
        ),
        topk_ratio=topk_ratio,
        tau=controller.config.tau,
        sink_blocks=[sink_first, blocks],
        sink_q=[sink_first, blocks],
        query_permutation=query_permutation,
        key_permutation=key_permutation,
        query_inverse=query_inverse,
        force_local_blocks=(not controller.reblock_enabled
                            if layout.role_sizes is not None and controller.config.force_local_blocks is None
                            else controller.config.force_local_blocks),
        reweight=controller.reweight_enabled,
        video_start=layout.video_start if direct_output else 0,
        **extra,
    )
    _profile_end(controller, sample)
    controller.backend = ("comfy-kitchen-spark-sep" if layout.role_sizes else "comfy-kitchen-spark-global")
    controller.output_in_original_layout = direct_output
    controller.counts["comfy_kitchen_calls"] += 1
    return output
