# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# 注意力后端选择器：根据硬件和配置自动选择最优的注意力计算后端
# 该模块负责在运行时根据硬件能力、模型配置等因素选择最适合的注意力后端，
# 包括FlashAttention、xFormers、Triton等不同的实现

import os  # 操作系统接口，用于读取环境变量
from contextlib import contextmanager  # 上下文管理器，用于资源管理
from dataclasses import dataclass  # 数据类装饰器，用于创建简单的数据结构
from functools import cache  # 缓存装饰器，用于函数结果缓存
from typing import Generator, Optional, Union  # 类型提示

import torch  # PyTorch深度学习框架

import vllm.envs as envs  # vLLM环境配置
from vllm.attention.backends.abstract import AttentionBackend  # 注意力后端抽象基类
from vllm.logger import init_logger  # 日志初始化
from vllm.platforms import _Backend, current_platform  # 平台和后端相关
from vllm.utils import STR_BACKEND_ENV_VAR, resolve_obj_by_qualname  # 工具函数

# 初始化日志记录器
logger = init_logger(__name__)


def backend_name_to_enum(backend_name: str) -> Optional[_Backend]:
    """将字符串后端名称转换为_Backend枚举值

    该函数用于将用户指定的后端名称字符串转换为对应的枚举值，
    支持验证后端名称的有效性。

    参数:
        backend_name: 后端名称字符串，如"flash_attn"、"xformers"等

    返回:
        Optional[_Backend]:
            - _Backend枚举值：如果backend_name是有效的内置类型
            - None：如果是无效的内置类型或加载了外部平台

    异常:
        AssertionError: 当backend_name为None时抛出
    """
    assert backend_name is not None  # 确保后端名称不为空
    return _Backend[backend_name] if backend_name in _Backend.__members__ else \
          None  # 如果后端名称在枚举成员中则返回对应枚举值，否则返回None


def get_env_variable_attn_backend() -> Optional[_Backend]:
    """获取环境变量指定的注意力后端覆盖设置

    该函数检查vLLM注意力后端环境变量，如果用户通过环境变量
    指定了特定的后端，则返回对应的后端枚举值。

    环境变量:
        VLLM_ATTENTION_BACKEND: 用户指定的注意力后端名称

    返回:
        Optional[_Backend]:
            - _Backend枚举值：如果指定了有效的后端覆盖
            - None：如果没有指定覆盖或指定了无效的后端

    示例:
        ```bash
        export VLLM_ATTENTION_BACKEND=flash_attn
        ```
    """
    backend_name = os.environ.get(STR_BACKEND_ENV_VAR)  # 从环境变量获取后端名称
    return (None
            if backend_name is None else backend_name_to_enum(backend_name))  # 转换并返回后端枚举值


# Global state allows a particular choice of backend
# to be forced, overriding the logic which auto-selects
# a backend based on system & workload configuration
# (default behavior if this variable is None)
#
# THIS SELECTION TAKES PRECEDENCE OVER THE
# VLLM_ATTENTION_BACKEND ENVIRONMENT VARIABLE
forced_attn_backend: Optional[_Backend] = None


def global_force_attn_backend(attn_backend: Optional[_Backend]) -> None:
    '''
    Force all attention operations to use a specified backend.

    Passing `None` for the argument re-enables automatic
    backend selection.,

    Arguments:

    * attn_backend: backend selection (None to revert to auto)
    '''
    global forced_attn_backend
    forced_attn_backend = attn_backend


def get_global_forced_attn_backend() -> Optional[_Backend]:
    '''
    Get the currently-forced choice of attention backend,
    or None if auto-selection is currently enabled.
    '''
    return forced_attn_backend


@dataclass(frozen=True)
class _IsSupported:
    can_import: bool
    head_size: bool
    dtype: bool

    def __bool__(self) -> bool:
        return self.can_import and self.head_size and self.dtype


def is_attn_backend_supported(
    attn_backend: Union[str, type[AttentionBackend]],
    head_size: int,
    dtype: torch.dtype,
    *,
    allow_import_error: bool = True,
) -> _IsSupported:
    if isinstance(attn_backend, str):
        try:
            attn_backend = resolve_obj_by_qualname(attn_backend)
        except ImportError:
            if not allow_import_error:
                raise

            return _IsSupported(can_import=False, head_size=False, dtype=False)

    assert isinstance(attn_backend, type)

    # TODO: Update the interface once V0 is removed
    if get_supported_head_sizes := getattr(attn_backend,
                                           "get_supported_head_sizes", None):
        is_head_size_supported = head_size in get_supported_head_sizes()
    elif validate_head_size := getattr(attn_backend, "validate_head_size",
                                       None):
        try:
            validate_head_size(head_size)
            is_head_size_supported = True
        except Exception:
            is_head_size_supported = False
    else:
        raise NotImplementedError(f"{attn_backend.__name__} does not support "
                                  "head size validation")

    if get_supported_dtypes := getattr(attn_backend, "get_supported_dtypes",
                                       None):
        is_dtype_supported = dtype in get_supported_dtypes()
    else:
        raise NotImplementedError(f"{attn_backend.__name__} does not support "
                                  "dtype validation")

    return _IsSupported(
        can_import=True,
        head_size=is_head_size_supported,
        dtype=is_dtype_supported,
    )


def get_attn_backend(
    head_size: int,
    dtype: torch.dtype,
    kv_cache_dtype: Optional[str],
    block_size: int,
    is_attention_free: bool = False,
    use_mla: bool = False,
) -> type[AttentionBackend]:
    """Selects which attention backend to use and lazily imports it."""
    # Accessing envs.* behind an @lru_cache decorator can cause the wrong
    # value to be returned from the cache if the value changes between calls.
    # To avoid this, we read envs.VLLM_USE_V1 here and pass it explicitly to the
    # private function.
    return _cached_get_attn_backend(
        head_size=head_size,
        dtype=dtype,
        kv_cache_dtype=kv_cache_dtype,
        block_size=block_size,
        is_attention_free=is_attention_free,
        use_v1=envs.VLLM_USE_V1,
        use_mla=use_mla,
    )


@cache
def _cached_get_attn_backend(
    head_size: int,
    dtype: torch.dtype,
    kv_cache_dtype: Optional[str],
    block_size: int,
    is_attention_free: bool,
    use_v1: bool = False,
    use_mla: bool = False,
) -> type[AttentionBackend]:
    # If there are no attention layers (e.g. we are running Mamba),
    # use the placeholder NO_ATTENTION
    if is_attention_free:
        from vllm.attention.backends.placeholder_attn import (
            PlaceholderAttentionBackend)
        return PlaceholderAttentionBackend

    # Check whether a particular choice of backend was
    # previously forced.
    #
    # THIS SELECTION OVERRIDES THE VLLM_ATTENTION_BACKEND
    # ENVIRONMENT VARIABLE.
    selected_backend = None
    backend_by_global_setting: Optional[_Backend] = (
        get_global_forced_attn_backend())
    if backend_by_global_setting is not None:
        selected_backend = backend_by_global_setting
    else:
        # Check the environment variable and override if specified
        backend_by_env_var: Optional[str] = envs.VLLM_ATTENTION_BACKEND
        if backend_by_env_var is not None:
            selected_backend = backend_name_to_enum(backend_by_env_var)
            if selected_backend is None:
                raise ValueError(
                    f"Invalid attention backend: '{backend_by_env_var}'. "
                    f"Valid backends are: {list(_Backend.__members__.keys())}")

    # get device-specific attn_backend
    # 平台层根据强制配置/环境变量/硬件特性三层规则返回最终后端实现
    attention_cls = current_platform.get_attn_backend_cls(
        selected_backend, head_size, dtype, kv_cache_dtype, block_size, use_v1,
        use_mla)
    if not attention_cls:
        raise ValueError(
            f"Invalid attention backend for {current_platform.device_name}")
    return resolve_obj_by_qualname(attention_cls)


@contextmanager
def global_force_attn_backend_context_manager(
        attn_backend: _Backend) -> Generator[None, None, None]:
    '''
    Globally force a vLLM attention backend override within a
    context manager, reverting the global attention backend
    override to its prior state upon exiting the context
    manager.

    Arguments:

    * attn_backend: attention backend to force

    Returns:

    * Generator
    '''

    # Save the current state of the global backend override (if any)
    original_value = get_global_forced_attn_backend()

    # Globally force the new backend override
    global_force_attn_backend(attn_backend)

    # Yield control back to the enclosed code block
    try:
        yield
    finally:
        # Revert the original global backend override, if any
        global_force_attn_backend(original_value)
