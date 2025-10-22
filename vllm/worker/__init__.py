# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Worker模块：vLLM的分布式工作进程实现
# 该模块包含了vLLM中负责模型推理的工作进程，支持多种硬件平台和并行策略
# Worker是vLLM分布式架构的核心组件，负责在单个GPU/设备上执行模型推理
