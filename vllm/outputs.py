# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# 输出数据结构模块：定义vLLM的各种输出格式和数据结构
# 该模块包含了文本生成、嵌入、分类等任务的所有输出类型定义，
# 是vLLM与外部系统交互的重要接口

import time  # 时间相关操作，用于性能统计和延迟测量
from collections.abc import MutableSequence  # 可变序列接口
from collections.abc import Sequence as GenericSequence  # 通用序列接口
from dataclasses import dataclass  # 数据类装饰器，用于创建简单的数据结构
from typing import Any, Generic, Optional, Union  # 类型提示

import torch  # PyTorch深度学习框架
from typing_extensions import TypeVar  # 类型变量，用于泛型编程

# vLLM相关导入
from vllm.logger import init_logger  # 日志初始化
from vllm.lora.request import LoRARequest  # LoRA适配器请求
from vllm.multimodal.inputs import MultiModalPlaceholderDict  # 多模态输入占位符字典
from vllm.sampling_params import RequestOutputKind  # 请求输出类型枚举
from vllm.sequence import (PromptLogprobs, RequestMetrics, SampleLogprobs,
                           SequenceGroup, SequenceGroupBase, SequenceStatus)  # 序列相关类型

# 初始化日志记录器
logger = init_logger(__name__)


@dataclass
class CompletionOutput:
    """单个补全候选（completion）的输出数据结构。

    参数:
        index: 该候选在请求中的索引（用于对齐多路输出）。
        text: 生成的文本内容（可能为增量）。
        token_ids: 生成文本对应的 token 序列（可能为增量）。
        cumulative_logprob: 累积对数概率（当请求 logprobs 时提供）。
        logprobs: 每步的 top-k 对数概率（当请求 logprobs 时提供）。
        finish_reason: 终止原因（如 `stop`、`length`、`eos_token` 等）。
        stop_reason: 触发停止的停止词或 token id；若因其它原因终止则为 None。
        lora_request: 生成时使用的 LoRA 适配请求（用于溯源与追踪）。

    设计说明:
        - 与 OpenAI 风格输出结构相近，便于上层服务对接；
        - 支持增量更新场景：当使用 `RequestOutputKind.DELTA` 时，`text`/`token_ids`
          仅携带新增片段，便于流式传输与前端拼接。
    """

    # 数据属性定义
    index: int  # 该候选在请求中的索引，用于对齐多路输出
    text: str  # 生成的文本内容，可能为增量更新
    token_ids: GenericSequence[int]  # 生成文本对应的token序列，可能为增量更新
    cumulative_logprob: Optional[float]  # 累积对数概率，当请求logprobs时提供
    logprobs: Optional[SampleLogprobs]  # 每步的top-k对数概率，当请求logprobs时提供
    finish_reason: Optional[str] = None  # 终止原因，如'stop'、'length'、'eos_token'等
    stop_reason: Union[int, str, None] = None  # 触发停止的停止词或token id，若因其它原因终止则为None
    lora_request: Optional[LoRARequest] = None  # 生成时使用的LoRA适配请求，用于溯源与追踪

    def finished(self) -> bool:
        """检查补全输出是否已完成

        通过检查finish_reason是否为None来判断生成是否完成。

        返回:
            bool: 如果生成已完成则返回True，否则返回False
        """
        return self.finish_reason is not None  # 如果finish_reason不为None，说明生成已完成

    def __repr__(self) -> str:
        """返回CompletionOutput对象的字符串表示

        用于调试和日志记录，显示所有重要的属性值。

        返回:
            str: 包含所有属性的格式化字符串表示
        """
        return (f"CompletionOutput(index={self.index}, "  # 输出索引
                f"text={self.text!r}, "  # 输出文本（使用repr格式）
                f"token_ids={self.token_ids}, "  # token ID序列
                f"cumulative_logprob={self.cumulative_logprob}, "  # 累积对数概率
                f"logprobs={self.logprobs}, "  # 对数概率信息
                f"finish_reason={self.finish_reason}, "  # 完成原因
                f"stop_reason={self.stop_reason})")  # 停止原因


@dataclass
class PoolingOutput:
    """单次池化任务（如embedding/分类）的原始张量输出

    该类封装了池化操作（如嵌入向量提取、分类logits等）的原始张量输出。
    主要用于embedding、分类、评分等非生成任务的结果存储。

    参数:
        data: 从模型隐藏态提取或聚合得到的张量，包含池化操作的结果
    """
    data: torch.Tensor  # 池化操作的输出张量

    def __repr__(self) -> str:
        """返回PoolingOutput对象的字符串表示

        用于调试和日志记录，显示张量数据的基本信息。

        返回:
            str: 包含张量信息的格式化字符串表示
        """
        return (f"PoolingOutput(data={self.data})")  # 输出张量信息

    def __eq__(self, other: object) -> bool:
        """比较两个PoolingOutput对象是否相等

        通过比较张量数据来判断两个池化输出是否相等。

        参数:
            other: 要比较的另一个对象

        返回:
            bool: 如果两个对象类型相同且张量数据完全相等则返回True，否则返回False
        """
        return (isinstance(other, self.__class__) and bool(  # 检查类型是否相同
            (self.data == other.data).all()))  # 检查张量数据是否完全相等


class RequestOutput:
    """一次补全请求的整体输出。

    参数:
        request_id: 请求唯一标识。
        prompt: 文本提示（对 enc-dec 模型为解码端提示）。
        prompt_token_ids: 提示对应的 token 序列（enc-dec 为解码端序列）。
        prompt_logprobs: 每个提示 token 的对数概率（若请求）。
        outputs: 候选输出序列列表（长度由 `n` 或 `best_of` 决定）。
        finished: 该请求是否已经完全结束。
        metrics: 与请求相关的指标统计（时延、token 数等）。
        lora_request: 生成使用的 LoRA 请求（用于追踪）。
        encoder_prompt: 编码端提示（decoder-only 模型为 None）。
        encoder_prompt_token_ids: 编码端提示的 token 序列。
        num_cached_tokens: 前缀缓存命中的 token 数，用于观测 prefix caching 效果。
        kv_transfer_params: 远端 KV 迁移的参数（供上层传输或复用）。

    设计说明:
        - 提供 `add()` 方法支持增量合并流式结果；
        - `from_seq_group()` 将底层 `SequenceGroup` 状态“装配”为用户友好结构，
          同时根据 `output_kind` 控制是否返回中间结果（流式/最终）。
    """

    def __init__(
        self,
        request_id: str,
        prompt: Optional[str],
        prompt_token_ids: Optional[list[int]],
        prompt_logprobs: Optional[PromptLogprobs],
        outputs: list[CompletionOutput],
        finished: bool,
        metrics: Optional[RequestMetrics] = None,
        lora_request: Optional[LoRARequest] = None,
        encoder_prompt: Optional[str] = None,
        encoder_prompt_token_ids: Optional[list[int]] = None,
        num_cached_tokens: Optional[int] = None,
        *,
        multi_modal_placeholders: Optional[MultiModalPlaceholderDict] = None,
        kv_transfer_params: Optional[dict[str, Any]] = None,
        # Forward compatibility, code that uses args added in new release can
        # still run with older versions of vLLM without breaking.
        **kwargs: Any,
    ) -> None:
        if kwargs:
            logger.warning_once("RequestOutput: Ignoring extra arguments: %s",
                                str(kwargs))
        self.request_id = request_id
        self.prompt = prompt
        self.prompt_token_ids = prompt_token_ids
        self.multi_modal_placeholders = multi_modal_placeholders or {}
        self.prompt_logprobs = prompt_logprobs
        self.outputs = outputs
        self.finished = finished
        self.metrics = metrics
        self.lora_request = lora_request
        self.encoder_prompt = encoder_prompt
        self.encoder_prompt_token_ids = encoder_prompt_token_ids
        self.num_cached_tokens = num_cached_tokens
        self.kv_transfer_params = kv_transfer_params

    def add(self, next_output: "RequestOutput", aggregate: bool) -> None:
        """Merge subsequent RequestOutput into this one"""

        self.finished |= next_output.finished
        self.kv_transfer_params = next_output.kv_transfer_params

        for next_completion in next_output.outputs:
            for i, completion in enumerate(self.outputs):
                if completion.index == next_completion.index:
                    if aggregate:
                        # 流式场景下累积文本/Token，保持输出顺序一致
                        # Merge outputs with same index
                        completion.text += next_completion.text
                        if not isinstance(completion.token_ids,
                                          MutableSequence):
                            completion.token_ids = list(completion.token_ids)
                        completion.token_ids.extend(next_completion.token_ids)
                        if next_completion.logprobs:
                            assert completion.logprobs is not None
                            completion.logprobs.extend(
                                next_completion.logprobs)
                        completion.cumulative_logprob = (
                            next_completion.cumulative_logprob)
                        completion.finish_reason = next_completion.finish_reason
                        completion.stop_reason = next_completion.stop_reason
                    else:
                        # Replace the output with the new one
                        self.outputs[i] = next_completion
                    break
            else:
                self.outputs.append(next_completion)

    @classmethod
    def from_seq_group(
        cls, seq_group: SequenceGroup, use_cache: bool,
        seq_id_to_seq_group: dict[str, SequenceGroupBase]
    ) -> Optional["RequestOutput"]:
        finished = seq_group.is_finished()

        if seq_group.request_id in seq_id_to_seq_group:
            group: SequenceGroupBase = seq_id_to_seq_group[
                seq_group.request_id]
            assembled_seq_group = group.maybe_assemble_group(seq_group)
            if finished:
                group.finish_seq(seq_group)
            if assembled_seq_group is None:
                return None

            # clear finished seq in seq_id_to_seq_group
            if len(group.to_be_finished) == 0:
                for sub_request_id in list(group.seq_id_to_index.keys()):
                    if sub_request_id in seq_id_to_seq_group:
                        del seq_id_to_seq_group[sub_request_id]

            return cls.from_seq_group(assembled_seq_group, use_cache,
                                      seq_id_to_seq_group)

        sampling_params = seq_group.sampling_params
        if sampling_params is None:
            raise ValueError(
                "Sampling parameters are missing for a CompletionRequest.")

        if sampling_params.output_kind == RequestOutputKind.FINAL_ONLY and (
                not finished):
            return None

        # Init cache (if needed)
        if use_cache and seq_group.cached_request_output is None:
            seq_group.cached_request_output = RequestOutput(  # type: ignore
                request_id="",
                prompt=None,
                prompt_token_ids=[],
                prompt_logprobs=None,
                outputs=[],
                finished=False)

        top_n_seqs = seq_group.get_seqs()

        # Create the outputs.
        # NOTE: We need omit logprobs here explicitly because the sequence
        # always has the logprobs of the sampled tokens even if the
        # logprobs are not requested.
        include_logprobs = sampling_params.logprobs is not None
        text_buffer_length = sampling_params.output_text_buffer_length
        delta = sampling_params.output_kind == RequestOutputKind.DELTA

        outputs = []
        include_prompt = True
        # num_cached_tokens should be the same for all the sequences
        num_cached_tokens = None
        for i, seq in enumerate(top_n_seqs):
            output_text = seq.get_output_text_to_return(
                text_buffer_length, delta)

            output_token_ids = seq.get_output_token_ids_to_return(delta)
            num_output_tokens = 1 if isinstance(output_token_ids,
                                                int) else len(output_token_ids)
            num_cached_tokens = seq.data.get_num_cached_tokens()

            output_logprobs = seq.output_logprobs if include_logprobs else None

            if delta:
                # Slice logprobs delta if applicable
                if output_logprobs:
                    # num_output_tokens can be 0 when n > 1 and request finishes
                    # before the others
                    if num_output_tokens > 0:
                        output_logprobs = output_logprobs[-num_output_tokens:]
                    else:
                        output_logprobs = None
                # Don't include prompt if this is after the first output
                # containing decode token ids
                if include_prompt and seq.get_output_len() > num_output_tokens:
                    include_prompt = False

            if use_cache:
                # Get cached output object
                cached_outputs = seq_group.cached_request_output.outputs  # type: ignore
                if i >= len(cached_outputs):
                    cached_outputs.append(
                        CompletionOutput(index=i,
                                         text="",
                                         token_ids=[],
                                         cumulative_logprob=None,
                                         logprobs=None,
                                         finish_reason=None,
                                         stop_reason=None))
                output = cached_outputs[i]

                # Init cached output object
                assert output.index == i
                output.text = output_text

                if isinstance(output_token_ids, int):
                    output.token_ids.clear()
                    output.token_ids.append(output_token_ids)
                else:
                    output.token_ids = output_token_ids

                output.cumulative_logprob = seq.get_cumulative_logprob() \
                    if include_logprobs else None
                output.logprobs = output_logprobs
                output.finish_reason = SequenceStatus.get_finished_reason(
                    seq.status)
                output.stop_reason = seq.stop_reason

            else:
                output = CompletionOutput(
                    top_n_seqs.index(seq), output_text, [output_token_ids]
                    if isinstance(output_token_ids, int) else output_token_ids,
                    seq.get_cumulative_logprob() if include_logprobs else None,
                    output_logprobs,
                    SequenceStatus.get_finished_reason(seq.status),
                    seq.stop_reason)

            outputs.append(output)

        # Every sequence in the sequence group should have the same prompt.
        if include_prompt:
            prompt = seq_group.prompt
            prompt_token_ids = seq_group.prompt_token_ids
            encoder_prompt = seq_group.encoder_prompt
            encoder_prompt_token_ids = seq_group.encoder_prompt_token_ids
            prompt_logprobs = seq_group.prompt_logprobs
        else:
            prompt = None
            prompt_token_ids = None
            encoder_prompt = None
            encoder_prompt_token_ids = None
            prompt_logprobs = None
        finished_time = time.time() if finished else None
        seq_group.set_finished_time(finished_time)

        init_kwargs = {
            "request_id": seq_group.request_id,
            "prompt": prompt,
            "prompt_token_ids": prompt_token_ids,
            "prompt_logprobs": prompt_logprobs,
            "outputs": outputs,
            "finished": finished,
            "metrics": seq_group.metrics,
            "lora_request": seq_group.lora_request,
            "encoder_prompt": encoder_prompt,
            "encoder_prompt_token_ids": encoder_prompt_token_ids,
            "num_cached_tokens": num_cached_tokens,
            "multi_modal_placeholders": seq_group.multi_modal_placeholders
        }

        if use_cache:
            request_output = seq_group.cached_request_output
            request_output.__init__(**init_kwargs)  # type: ignore
        else:
            request_output = cls(**init_kwargs)  # type: ignore

        return request_output

    def __repr__(self) -> str:
        return (f"RequestOutput(request_id={self.request_id}, "
                f"prompt={self.prompt!r}, "
                f"prompt_token_ids={self.prompt_token_ids}, "
                f"encoder_prompt={self.encoder_prompt!r}, "
                f"encoder_prompt_token_ids={self.encoder_prompt_token_ids}, "
                f"prompt_logprobs={self.prompt_logprobs}, "
                f"outputs={self.outputs}, "
                f"finished={self.finished}, "
                f"metrics={self.metrics}, "
                f"lora_request={self.lora_request}, "
                f"num_cached_tokens={self.num_cached_tokens}, "
                f"multi_modal_placeholders={self.multi_modal_placeholders})")


_O = TypeVar("_O", default=PoolingOutput)


class PoolingRequestOutput(Generic[_O]):
    """一次池化请求（如 embedding/分类/评分）的统一输出容器。

    参数:
        request_id: 请求唯一标识。
        outputs: 池化后的具体结果（见 `PoolingOutput`）。
        prompt_token_ids: 输入提示对应的 token 序列。
        finished: 是否完成。
    """

    def __init__(self, request_id: str, outputs: _O,
                 prompt_token_ids: list[int], finished: bool):
        self.request_id = request_id
        self.prompt_token_ids = prompt_token_ids
        self.finished = finished
        self.outputs = outputs

    @staticmethod
    def from_seq_group(seq_group: SequenceGroup) -> "PoolingRequestOutput":
        pooled_data = seq_group.pooled_data
        assert pooled_data is not None

        data = pooled_data.to(dtype=torch.float32, device="cpu")
        output = PoolingOutput(data)
        prompt_token_ids = seq_group.prompt_token_ids
        finished = seq_group.is_finished()

        return PoolingRequestOutput(seq_group.request_id, output,
                                    prompt_token_ids, finished)

    def __repr__(self):
        return (f"{type(self).__name__}(request_id={self.request_id!r}, "
                f"outputs={self.outputs!r}, "
                f"prompt_token_ids={self.prompt_token_ids}, "
                f"finished={self.finished})")


class RequestOutputFactory:

    @staticmethod
    def create(seq_group: SequenceGroup,
               seq_id_to_seq_group: dict[str, SequenceGroupBase],
               use_cache: bool = False):
        if seq_group.pooled_data is not None:
            return PoolingRequestOutput.from_seq_group(seq_group)
        else:
            return RequestOutput.from_seq_group(seq_group, use_cache,
                                                seq_id_to_seq_group)


@dataclass
class EmbeddingOutput:
    """单条向量嵌入结果。

    参数:
        embedding: 浮点向量（长度等于模型隐藏维度）。
    """
    embedding: list[float]

    @staticmethod
    def from_base(pooling_output: PoolingOutput):
        pooled_data = pooling_output.data
        if pooled_data.ndim != 1:
            raise ValueError("pooled_data should be a 1-D embedding vector")

        return EmbeddingOutput(pooled_data.tolist())

    @property
    def hidden_size(self) -> int:
        return len(self.embedding)

    def __repr__(self) -> str:
        return f"EmbeddingOutput(hidden_size={self.hidden_size})"


class EmbeddingRequestOutput(PoolingRequestOutput[EmbeddingOutput]):

    @staticmethod
    def from_base(request_output: PoolingRequestOutput):
        return EmbeddingRequestOutput(
            request_id=request_output.request_id,
            outputs=EmbeddingOutput.from_base(request_output.outputs),
            prompt_token_ids=request_output.prompt_token_ids,
            finished=request_output.finished,
        )


@dataclass
class ClassificationOutput:
    """单条分类结果（概率向量）。

    参数:
        probs: 每个类别的概率（长度等于类别数）。
    """
    probs: list[float]

    @staticmethod
    def from_base(pooling_output: PoolingOutput):
        # pooling_output shape: (num_classes)
        pooled_data = pooling_output.data
        if pooled_data.ndim != 1:
            raise ValueError("pooled_data should be a 1-D probability vector")

        return ClassificationOutput(pooled_data.tolist())

    @property
    def num_classes(self) -> int:
        return len(self.probs)

    def __repr__(self) -> str:
        return f"ClassificationOutput(num_classes={self.num_classes})"


class ClassificationRequestOutput(PoolingRequestOutput[ClassificationOutput]):

    @staticmethod
    def from_base(request_output: PoolingRequestOutput):
        return ClassificationRequestOutput(
            request_id=request_output.request_id,
            outputs=ClassificationOutput.from_base(request_output.outputs),
            prompt_token_ids=request_output.prompt_token_ids,
            finished=request_output.finished,
        )


@dataclass
class ScoringOutput:
    """单条打分结果（标量）。

    参数:
        score: 相似度或评分标量。
    """
    score: float

    @staticmethod
    def from_base(pooling_output: PoolingOutput):
        # pooling_output shape:
        #   classify task: (num_classes) num_classes == 1
        #   embed task: a scalar value
        pooled_data = pooling_output.data.squeeze()
        if pooled_data.ndim != 0:
            raise ValueError("pooled_data should be a scalar score")

        return ScoringOutput(pooled_data.item())

    def __repr__(self) -> str:
        return f"ScoringOutput(score={self.score})"


class ScoringRequestOutput(PoolingRequestOutput[ScoringOutput]):

    @staticmethod
    def from_base(request_output: PoolingRequestOutput):
        return ScoringRequestOutput(
            request_id=request_output.request_id,
            outputs=ScoringOutput.from_base(request_output.outputs),
            prompt_token_ids=request_output.prompt_token_ids,
            finished=request_output.finished,
        )
