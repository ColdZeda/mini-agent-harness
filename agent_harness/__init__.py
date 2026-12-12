"""agent_harness —— 从零实现的最小可用 Agent Runtime。

不依赖任何 agent 框架。分层：

- ``protocol``  消息与工具调用的数据结构
- ``tools``     工具定义、注册表、内置工具
- ``llm``       LLM 客户端（OpenAI 兼容）与响应解析
- ``context``   context 拼装、轮次上限、截断压缩
- ``session``   session 隔离与 JSON 持久化
- ``trace``     工具调用与 loop 步骤的可观测记录
- ``runtime``   主循环控制流
- ``cli``       交互式入口
"""

__version__ = "0.1.0"
