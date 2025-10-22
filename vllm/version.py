# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# 版本管理模块：提供vLLM的版本信息和版本比较功能
# 该模块负责从自动生成的版本文件中导入版本信息，并提供版本比较工具函数

# 尝试从自动生成的版本文件导入版本信息
try:
    from ._version import __version__, __version_tuple__  # 导入版本字符串和版本元组
except Exception as e:
    # 如果导入失败，导入警告模块并发出警告
    import warnings

    # 发出运行时警告，提示无法读取提交哈希
    warnings.warn(f"Failed to read commit hash:\n{e}",
                  RuntimeWarning,  # 运行时警告类型
                  stacklevel=2)  # 警告堆栈级别

    # 设置默认的开发版本信息
    __version__ = "dev"  # 默认版本字符串为"dev"
    __version_tuple__ = (0, 0, __version__)  # 默认版本元组


def _prev_minor_version_was(version_str):
    """检查给定版本是否匹配前一个次要版本

    该函数用于检查提供的版本字符串是否与当前版本的前一个次要版本匹配。
    主要用于--show-hidden-metrics-for-version参数的功能实现。

    参数:
        version_str: 要检查的版本字符串，如'0.6'

    返回:
        bool: 如果版本匹配则返回True，否则返回False

    示例:
        如果当前版本是0.7.4，提供的version_str是'0.6'，则返回True

    注意:
        当发布1.0版本时，此函数需要更新逻辑
    """
    # 如果是开发版本树，匹配任何版本
    if __version_tuple__[0:2] == (0, 0):  # 检查前两个版本号是否为(0, 0)
        return True  # 开发版本匹配任何版本

    # 注意：当发布1.0版本时，此逻辑需要修改！
    assert __version_tuple__[0] == 0  # 断言主版本号为0
    assert isinstance(__version_tuple__[1], int)  # 断言次要版本号为整数
    # 构造前一个次要版本的字符串并比较
    return version_str == f"{__version_tuple__[0]}.{__version_tuple__[1] - 1}"


def _prev_minor_version():
    """返回前一个次要版本号，用于测试目的

    该函数构造并返回当前版本的前一个次要版本号字符串。
    主要用于测试和版本比较功能。

    返回:
        str: 前一个次要版本的字符串表示

    注意:
        在开发版本树中，这可能返回"0.-1"，但功能正常
    """
    # 断言次要版本号为整数类型
    assert isinstance(__version_tuple__[1], int)
    # 构造并返回前一个次要版本号字符串
    return f"{__version_tuple__[0]}.{__version_tuple__[1] - 1}"
