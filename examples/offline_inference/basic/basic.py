# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
import os

# 添加导入跟踪
print(f"当前工作目录: {os.getcwd()}")
print(f"脚本目录: {os.path.dirname(os.path.abspath(__file__))}")
print(f"sys.path[0]: {sys.path[0]}")
print("-" * 50)

class ImportTracer:
    def __init__(self):
        self.original_import = __import__
        
    def trace_import(self, name, globals=None, locals=None, fromlist=(), level=0):
        if 'vllm' in name or (fromlist and any('vllm' in str(f) for f in fromlist)):
            print(f"导入模块: {name}")
            if fromlist:
                print(f"  从模块: {fromlist}")
            if level > 0:
                print(f"  相对导入层级: {level}")
        
        try:
            result = self.original_import(name, globals, locals, fromlist, level)
            if ('vllm' in name or (fromlist and any('vllm' in str(f) for f in fromlist))) and hasattr(result, '__file__') and result.__file__:
                print(f"  -> 加载自: {result.__file__}")
            return result
        except Exception as e:
            if 'vllm' in name or (fromlist and any('vllm' in str(f) for f in fromlist)):
                print(f"  -> 导入失败: {e}")
            raise

# 安装追踪器
tracer = ImportTracer()
import builtins
builtins.__import__ = tracer.trace_import

print("开始导入 vllm...")
try:
    from vllm import LLM, SamplingParams
    import vllm
    
    print('-----------')
    print(sys.path)
    print('-----------')
    print(vllm.__file__)
    print('-----------')
    
except Exception as e:
    print(f"导入失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 恢复原始导入
builtins.__import__ = tracer.original_import

# 原始的 basic.py 代码
# Sample prompts.
prompts = [
    "Hello, my name is",
    "The president of the United States is",
    "The capital of France is",
    "The future of AI is",
]
# Create a sampling params object.
sampling_params = SamplingParams(temperature=0.8, top_p=0.95)


def main():
    # Create an LLM.
    llm = LLM(model="facebook/opt-125m")
    # Generate texts from the prompts.
    # The output is a list of RequestOutput objects
    # that contain the prompt, generated text, and other information.
    outputs = llm.generate(prompts, sampling_params)
    # Print the outputs.
    print("\nGenerated Outputs:\n" + "-" * 60)
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"Prompt:    {prompt!r}")
        print(f"Output:    {generated_text!r}")
        print("-" * 60)


if __name__ == "__main__":
    main()
