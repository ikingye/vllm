# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM: 一个高吞吐量和内存高效的大语言模型推理引擎

vLLM是一个专为大语言模型(LLM)设计的高性能推理引擎，具有以下特点：
- 高吞吐量：通过PagedAttention和连续批处理技术实现
- 内存高效：动态内存管理和KV缓存优化
- 分布式支持：支持多GPU张量并行和流水线并行
- 易于使用：提供简单易用的Python API和OpenAI兼容接口
"""

# 版本信息导入：version.py应该作为独立库，我们总是首先导入版本库
# 这种假设对于某些定制化场景至关重要，确保版本信息在模块加载前就可用
from .version import __version__, __version_tuple__  # isort:skip

import typing

# 环境变量覆盖应该在导入任何其他模块之前导入，以确保环境变量在任何其他模块导入之前就被设置
# 这对于配置管理和环境隔离非常重要
import vllm.env_override  # noqa: F401

# 模块属性映射表：定义vLLM包对外暴露的主要类和函数的导入路径
# 这个字典用于延迟导入，避免在包初始化时加载所有模块，提高启动性能
MODULE_ATTRS = {
    # 引擎相关类：用于配置和创建LLM引擎
    "AsyncEngineArgs": ".engine.arg_utils:AsyncEngineArgs",  # 异步引擎参数配置类
    "EngineArgs": ".engine.arg_utils:EngineArgs",  # 引擎参数配置类
    "AsyncLLMEngine": ".engine.async_llm_engine:AsyncLLMEngine",  # 异步LLM引擎
    "LLMEngine": ".engine.llm_engine:LLMEngine",  # 同步LLM引擎

    # 高级API入口点
    "LLM": ".entrypoints.llm:LLM",  # 面向用户的高级LLM接口
    "initialize_ray_cluster": ".executor.ray_utils:initialize_ray_cluster",  # Ray集群初始化函数

    # 输入类型：定义各种输入格式
    "PromptType": ".inputs:PromptType",  # 提示类型联合类型
    "TextPrompt": ".inputs:TextPrompt",  # 文本提示类型
    "TokensPrompt": ".inputs:TokensPrompt",  # Token ID提示类型

    # 模型注册表：用于模型加载和管理
    "ModelRegistry": ".model_executor.models:ModelRegistry",  # 模型注册表

    # 参数配置类：控制生成和池化行为
    "SamplingParams": ".sampling_params:SamplingParams",  # 采样参数配置
    "PoolingParams": ".pooling_params:PoolingParams",  # 池化参数配置

    # 输出类型：定义各种输出格式
    "ClassificationOutput": ".outputs:ClassificationOutput",  # 分类输出
    "ClassificationRequestOutput": ".outputs:ClassificationRequestOutput",  # 分类请求输出
    "CompletionOutput": ".outputs:CompletionOutput",  # 补全输出
    "EmbeddingOutput": ".outputs:EmbeddingOutput",  # 嵌入输出
    "EmbeddingRequestOutput": ".outputs:EmbeddingRequestOutput",  # 嵌入请求输出
    "PoolingOutput": ".outputs:PoolingOutput",  # 池化输出
    "PoolingRequestOutput": ".outputs:PoolingRequestOutput",  # 池化请求输出
    "RequestOutput": ".outputs:RequestOutput",  # 通用请求输出
    "ScoringOutput": ".outputs:ScoringOutput",  # 评分输出
    "ScoringRequestOutput": ".outputs:ScoringRequestOutput",  # 评分请求输出
}

# 类型检查时的导入：仅在静态类型检查时导入，避免运行时开销
# 这些导入用于IDE和类型检查器的智能提示和类型验证
if typing.TYPE_CHECKING:
    # 引擎相关类型导入
    from vllm.engine.arg_utils import AsyncEngineArgs, EngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine
    from vllm.engine.llm_engine import LLMEngine
    from vllm.entrypoints.llm import LLM
    from vllm.executor.ray_utils import initialize_ray_cluster

    # 输入类型导入
    from vllm.inputs import PromptType, TextPrompt, TokensPrompt

    # 模型注册表导入
    from vllm.model_executor.models import ModelRegistry

    # 输出类型导入
    from vllm.outputs import (ClassificationOutput,
                              ClassificationRequestOutput, CompletionOutput,
                              EmbeddingOutput, EmbeddingRequestOutput,
                              PoolingOutput, PoolingRequestOutput,
                              RequestOutput, ScoringOutput,
                              ScoringRequestOutput)

    # 参数配置类型导入
    from vllm.pooling_params import PoolingParams
    from vllm.sampling_params import SamplingParams
else:
    # 运行时动态属性获取：实现延迟导入机制
    # 当用户访问vLLM包的属性时，动态导入对应的模块和类
    def __getattr__(name: str) -> typing.Any:
        from importlib import import_module

        # 检查请求的属性是否在预定义的模块属性映射中
        if name in MODULE_ATTRS:
            # 解析模块路径和属性名：格式为 "module_path:attribute_name"
            module_name, attr_name = MODULE_ATTRS[name].split(":")
            # 动态导入模块
            module = import_module(module_name, __package__)
            # 返回模块中的指定属性
            return getattr(module, attr_name)
        else:
            # 如果属性不存在，抛出AttributeError
            raise AttributeError(
                f'module {__package__} has no attribute {name}')


# 公共API导出列表：定义vLLM包对外暴露的所有公共接口
# 这些是用户可以直接从vllm包导入的类和函数
__all__ = [
    # 版本信息
    "__version__",  # 版本字符串，如 "0.2.0"
    "__version_tuple__",  # 版本元组，如 (0, 2, 0)

    # 高级API：面向用户的主要接口
    "LLM",  # 高级LLM类，提供简单的文本生成接口

    # 模型管理
    "ModelRegistry",  # 模型注册表，用于模型加载和管理

    # 输入类型：定义各种输入格式
    "PromptType",  # 提示类型联合类型
    "TextPrompt",  # 文本提示类型
    "TokensPrompt",  # Token ID提示类型

    # 参数配置：控制生成和池化行为
    "SamplingParams",  # 采样参数，控制文本生成行为
    "PoolingParams",  # 池化参数，控制嵌入和分类行为

    # 输出类型：定义各种输出格式
    "RequestOutput",  # 通用请求输出基类
    "CompletionOutput",  # 文本补全输出
    "PoolingOutput",  # 池化操作输出
    "PoolingRequestOutput",  # 池化请求输出
    "EmbeddingOutput",  # 嵌入向量输出
    "EmbeddingRequestOutput",  # 嵌入请求输出
    "ClassificationOutput",  # 分类结果输出
    "ClassificationRequestOutput",  # 分类请求输出
    "ScoringOutput",  # 相似度评分输出
    "ScoringRequestOutput",  # 评分请求输出

    # 引擎相关：底层引擎接口
    "LLMEngine",  # 同步LLM引擎
    "EngineArgs",  # 引擎参数配置
    "AsyncLLMEngine",  # 异步LLM引擎
    "AsyncEngineArgs",  # 异步引擎参数配置

    # 分布式支持
    "initialize_ray_cluster",  # Ray集群初始化函数
]
