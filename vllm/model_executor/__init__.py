# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# 模型执行器模块：负责模型的前向推理、参数管理和采样元数据处理
# 这个模块是vLLM的核心组件之一，提供了模型执行所需的各种工具和数据结构

# 参数管理相关导入：用于模型参数的存储、打包和优化
from vllm.model_executor.parameter import (BasevLLMParameter,  # 基础vLLM参数类
                                           PackedvLLMParameter)  # 打包的vLLM参数类

# 采样元数据相关导入：用于管理采样过程中的元数据信息
from vllm.model_executor.sampling_metadata import (SamplingMetadata,  # 采样元数据类
                                                   SamplingMetadataCache)  # 采样元数据缓存类

# 工具函数导入：提供模型执行过程中的辅助功能
from vllm.model_executor.utils import set_random_seed  # 设置随机种子函数

# 公共API导出列表：定义model_executor模块对外暴露的接口
__all__ = [
    # 采样元数据相关
    "SamplingMetadata",  # 采样元数据类，包含采样过程中需要的各种信息
    "SamplingMetadataCache",  # 采样元数据缓存，用于优化重复采样操作

    # 工具函数
    "set_random_seed",  # 设置随机种子，确保结果可重现

    # 参数管理相关
    "BasevLLMParameter",  # 基础vLLM参数类，提供参数管理的基本功能
    "PackedvLLMParameter",  # 打包的vLLM参数类，用于参数的高效存储和传输
]
