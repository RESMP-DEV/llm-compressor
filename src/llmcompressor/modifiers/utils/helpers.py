"""
Helper functions for modifier operations and weight management.

Provides utility functions for updating layer weights, managing
global scales for quantization, and handling fused layer operations in
neural network compression workflows. Supports specialized quantization
strategies like NVFP4.
"""

from typing import List, Tuple

import torch
from compressed_tensors.quantization import QuantizationStrategy
from compressed_tensors.utils import align_modules, update_parameter_data
from torch.nn import Linear, Module

__all__ = ["update_fused_layer_weight_global_scales"]


def update_fused_layer_weight_global_scales(submodule: torch.nn.Module):
    """
    When running NVFP4 quantization, update the global scale
    such that q,k,v layers are treated as one tensor with the same
    global_scale and gate_proj/up_proj layers are treated as one tensor
    with the same global scale. This is requirement currently being set
    by vLLM and may be removed in the future OR potentially make it
    an optional step.

    :param model: model to quantize
    """

    def _is_attention_module(module: Module):
        name = module.__class__.__name__.lower()
        # Broaden detection to support Qwen3-Next hybrid attention variants
        attn_like = "attention" in name or "gateddeltanet" in name or "gatedattention" in name
        return attn_like and (
            hasattr(module, "k_proj")
            or hasattr(module, "v_proj")
            or hasattr(module, "q_proj")
            or hasattr(module, "qkv_proj")
            or hasattr(module, "kv_proj")
            or hasattr(module, "qk_proj")
        )

    def _is_mlp_module(module: Module):
        return "mlp" in module.__class__.__name__.lower() and (
            hasattr(module, "gate_proj") or hasattr(module, "up_proj")
        )

    def _is_qwen3next_moe_mlp(module: Module) -> bool:
        """Detect Qwen3-Next MoE expert MLPs that use fused gate_up + down.

        Many Qwen3-Next variants expose a fused "gate_up_proj" and a
        separate "down_proj" inside each expert. For NVFP4 MoE in vLLM,
        w1 (gate_up) and w3 (down) global scales must match; otherwise
        accuracy can degrade severely.
        """
        return hasattr(module, "gate_up_proj") and hasattr(module, "down_proj")

    def _valid_tensor_group_quant(layer_list: List[Linear]):
        """
        Return True if all the linear layers in the layer_list are
        TENSOR_GROUP quantized.
        """
        for layer in layer_list:
            scheme = getattr(layer, "quantization_scheme", None)
            if scheme is None:
                return False

            weight_quant_args = scheme.weights

            if weight_quant_args is None:
                return False

            if weight_quant_args.strategy != QuantizationStrategy.TENSOR_GROUP:
                return False
        return True

    def _collect_attention_linears(module: Module) -> List[Linear]:
        # Find known projection variants across attention implementations
        candidates: List[Tuple[str, Linear]] = []
        for name in (
            "q_proj",
            "k_proj",
            "v_proj",
            "qkv_proj",
            "kv_proj",
            "qk_proj",
        ):
            if hasattr(module, name):
                layer = getattr(module, name)
                if isinstance(layer, Linear):
                    candidates.append((name, layer))
        # If a fused qkv exists, nothing to fuse
        if any(n == "qkv_proj" for n, _ in candidates):
            return []
        return [l for _, l in candidates]

    if _is_attention_module(submodule):
        linears = _collect_attention_linears(submodule)
        # Nothing to do if fewer than 2 linears or unsupported quant setup
        if len(linears) < 2 or not _valid_tensor_group_quant(linears):
            pass
        else:
            with align_modules(linears):
                global_scale = torch.min(
                    torch.cat(tuple(l.weight_global_scale.data for l in linears))
                ).reshape([1])
            for l in linears:
                update_parameter_data(l, global_scale, "weight_global_scale")
            del global_scale

    if _is_mlp_module(submodule):
        if not _valid_tensor_group_quant([submodule.gate_proj, submodule.up_proj]):
            return

        with align_modules([submodule.gate_proj, submodule.up_proj]):
            global_scale = torch.min(
                torch.cat(
                    (
                        submodule.gate_proj.weight_global_scale.data,
                        submodule.up_proj.weight_global_scale.data,
                    )
                )
            ).reshape([1])

        update_parameter_data(submodule.gate_proj, global_scale, "weight_global_scale")
        update_parameter_data(submodule.up_proj, global_scale, "weight_global_scale")

        del global_scale

    # Align global scales for Qwen3-Next MoE expert MLPs (gate_up vs down)
    if _is_qwen3next_moe_mlp(submodule):
        gate_up = getattr(submodule, "gate_up_proj", None)
        down = getattr(submodule, "down_proj", None)
        if isinstance(gate_up, Linear) and isinstance(down, Linear):
            if _valid_tensor_group_quant([gate_up, down]):
                with align_modules([gate_up, down]):
                    global_scale = torch.min(
                        torch.cat(
                            (
                                gate_up.weight_global_scale.data,
                                down.weight_global_scale.data,
                            )
                        )
                    ).reshape([1])
                update_parameter_data(gate_up, global_scale, "weight_global_scale")
                update_parameter_data(down, global_scale, "weight_global_scale")
                del global_scale

    # Align base MLP gate vs down, if present (non-fused gate/up + down)
    if hasattr(submodule, "down_proj") and (
        hasattr(submodule, "gate_proj") or hasattr(submodule, "up_proj")
    ):
        pairs: List[Linear] = []
        if hasattr(submodule, "gate_proj") and isinstance(submodule.gate_proj, Linear):
            pairs.append(submodule.gate_proj)
        if isinstance(submodule.down_proj, Linear):
            pairs.append(submodule.down_proj)
        if len(pairs) == 2 and _valid_tensor_group_quant(pairs):
            with align_modules(pairs):
                global_scale = torch.min(
                    torch.cat(tuple(l.weight_global_scale.data for l in pairs))
                ).reshape([1])
            for l in pairs:
                update_parameter_data(l, global_scale, "weight_global_scale")
            del global_scale
