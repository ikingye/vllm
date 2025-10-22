# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# 注意力机制模块：vLLM的核心注意力计算实现
# 该模块实现了高效的注意力计算，包括PagedAttention、FlashAttention等优化技术
# 支持多种硬件后端和注意力变体，是vLLM高性能的关键组件

# 注意力后端抽象接口导入：定义注意力计算的标准接口
from vllm.attention.backends.abstract import (AttentionBackend,  # 注意力后端抽象基类
                                              AttentionMetadata,  # 注意力元数据
                                              AttentionMetadataBuilder,  # 注意力元数据构建器
                                              AttentionState,  # 注意力状态
                                              AttentionType)  # 注意力类型枚举

# 注意力层实现导入：具体的注意力计算层
from vllm.attention.layer import Attention

# 注意力后端选择器导入：根据硬件和配置选择合适的注意力后端
from vllm.attention.selector import get_attn_backend

# 公共API导出列表：定义attention模块对外暴露的接口
__all__ = [
    # 核心注意力类
    "Attention",  # 注意力计算层，支持多种注意力机制

    # 注意力后端相关
    "AttentionBackend",  # 注意力后端抽象基类，定义标准接口
    "AttentionMetadata",  # 注意力元数据，包含计算所需的信息
    "AttentionMetadataBuilder",  # 注意力元数据构建器，用于创建元数据
    "AttentionState",  # 注意力状态，管理注意力计算的状态信息
    "AttentionType",  # 注意力类型枚举，定义不同的注意力计算模式

    # 工具函数
    "get_attn_backend",  # 获取合适的注意力后端，根据硬件和配置自动选择
]
