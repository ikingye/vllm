# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# 分布式模块：vLLM的分布式计算和通信组件
# 该模块包含了vLLM的分布式功能，包括：
# - 通信操作：多GPU/多节点间的数据通信
# - 并行状态：分布式并行计算的状态管理
# - 设备通信器：不同硬件平台的通信实现
# - KV传输：KV缓存在不同设备间的传输

from .communication_op import *  # 导入所有通信操作
from .parallel_state import *  # 导入所有并行状态管理
from .utils import *  # 导入所有分布式工具函数
