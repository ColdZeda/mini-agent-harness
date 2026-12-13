# 问题解决记录

实现过程中发现并处理的问题，按「怎么发现的」分类记录。
**不是所有问题都要改**——有几条是权衡后决定不修，理由也写在这里。

一共 23 条：修掉 8 个真会出错的、清掉 8 处冗余、6 条明确不修；
另有 1 条是后来真机跑出来的，**知道有问题、先不修**，单列在第三节。

---

## 一、会出真错的（8 条）

### 1. 模型什么都没说 → 用户看到一片空白

- **现象**：模型返回空 `content`、也没有 `tool_calls` 时，`answer = parsed.text` 拿到空串，
  最终答案就是空字符串——界面上一片空白，没有回答也没有报错。
- **怎么发现的**：读主循环时问自己“如果模型什么都不说会怎样”，再去看 `parse_completion` 对空响应会产出什么。
- **解决**：`answer = parsed.text or "（模型没有给出有效回复，可以让我重试）"`。
- **验证**：喂一个空回复的 FakeLLM，`run()` 返回兜底文案而不是空串。

### 2. 压缩可能“越压越长”

- **现象**：只丢 1 条、又插 1 条压缩说明 → 条数不变，信息还少了。实测 5 条进、5 条出。
- **怎么发现的**：做“压缩切点”练习题时算出来的，然后在真实历史长度上复现。
- **解决**：`if dropped <= 1: return list(history), 0` —— 只丢 1 条不值得压。
- **验证**：`kept=4` 时输入 5 条 → `dropped=0`，不再做无意义压缩。

### 3. `/list` 里冒出假的 session

- **现象**：待办存在 `<session_dir>/<id>.todo.json`，和 session 同目录，而 `list_ids()` 是
  `glob("*.json")`。于是一次 `/list` 会多出 `w1.todo`、还会多出 `memory`——它们都不是窗口。
  更糟的是 `/switch w1.todo` 能通过 id 白名单（`.` 合法），然后加载失败。
- **怎么发现的**：**真跑一遍**撞见的（`/list` 输出里多一行）。后来写测试时又确认了一次：
  造一个 `w1.todo.json` 之后，`list_ids()` 的返回里就多出一个 `w1.todo`。
- **解决**：不动 `list_ids`，改**数据放哪儿**——`todo` 存 `<session_dir>/data/todos/<id>.json`，
  `memory` 存 `<session_dir>/data/memory.json`。session 目录顶层只剩真 session。
- **验证**：真机跑完目录只有 `w1.json` + `data/todos/w1.json`；`list_ids()` 返回 `['w1']`；
  `tests/test_fixes.py` 里两条测试锁住这个行为。

### 4. `/switch` 输错 id 会静默新建空窗口

- **现象**：`/switch w11` 打错一个字，不报错，直接新建一个空 session 切过去，下次 `/list` 多一条垃圾。
- **怎么发现的**：翻 `cli.py` 的三个 session 调用点，发现 `/switch` 用的是 `load_or_create`
  ——那个函数的语义是“续聊，没有就新建”，用在切换上就错了。
- **解决**：`/switch` 改用 `store.load()`，不存在就抛错，cli 打一句「切换失败：session 'w11' 不存在」。
- **验证**：真机第 14 步；`tests/test_wiring.py::test_switch_to_missing_session_does_not_create_one`。

### 5. 配置变量名和 `.env.example` 对不上（真机启动即失败）

- **现象**：`config.py` 读 `LLM_API_KEY` / `LLM_MODEL` / `AGENT_MAX_MESSAGES`，
  而 `.env.example` 写的是 `OPENAI_API_KEY` / `OPENAI_MODEL` / `AGENT_MAX_HISTORY`。
  照着 `.env.example` 填好 key 启动，直接报「缺少 LLM_API_KEY」，**代码一行都没跑就退出**。
- **怎么发现的**：175 个测试全绿之后，准备真机启动，照着 `.env.example` 逐行抄 key 时对出来的。
  **这条测试永远发现不了——测试从不读环境变量。**
- **解决**：以 `.env.example` 为准，四个变量名统一；顺带补上 `request_timeout`（读
  `AGENT_REQUEST_TIMEOUT`），由 `cli.py` 传给 LLM 客户端。
- **验证**：`tests/test_fixes.py` 里三条——新名字能读到、旧名字被忽略、超时不是数字要报错。

### 6. `AGENT_MAX_HISTORY` 设得太小 → 启动吐 traceback

- **现象**：`.env` 里写 `AGENT_MAX_HISTORY=5`（小于 `keep_recent` 默认 12），
  `ContextConfig.__post_init__` 抛 `ValueError`，而 `cli.main` 只捕获 `ConfigError`
  → 用户看到一整段 traceback。
- **怎么发现的**：**写第 5 条的回归测试时**随手用了 `AGENT_MAX_HISTORY=7`，测试红了才顺出来。
  这条不是读代码看出来的，是“补测试”这个动作挖出来的。
- **解决**：`Config.from_env` 里把 `ContextConfig(...)` 包进 `try/except ValueError`，
  转成 `ConfigError("context 配置非法：…")`。
- **验证**：坏配置启动输出 `配置错误：context 配置非法：max_messages 不能小于 keep_recent`，退出码 2。

### 7. 工具报错直接抛出去会毁掉整轮对话

- **现象**：模型记错工具名、传错参数类型，这些是**高频行为**，不是系统故障。
  如果让异常穿到主循环，整个 run 终止，用户什么也拿不到。
- **怎么发现的**：写 `runtime` 时先想清“哪些错误该回传给模型、哪些该终止”，再落代码。
- **解决**：三层防线，全部转成一条 `tool` 消息回给模型：
  ① 参数不是合法 JSON → 不碰工具，直接回“请重新输出合法 JSON”；
  ② 工具主动抛 `ToolError` → 回错误文本；③ 任何意外异常 → 回 `类型: 消息`。
- **验证**：`test_unknown_tool_does_not_crash`；另外开发时用 `registry.dispatch("不存在", ...)`
  手工确认过一次——抛的是 `ToolError`，不是让异常穿出去。

### 8. 工具卡住会把整个 CLI 拖死

- **现象**：工具是同步函数，一旦内部卡住（网络、死循环），主线程跟着卡。
- **解决**：`registry._run_with_timeout` 在 daemon 线程里跑工具，超时就**放弃等待**、
  抛 `ToolError("工具执行超时")`，模型收到后可以换个方式。
- **验证**：把超时调到 0.05s 跑一个 sleep 0.5s 的工具，0.055s 就返回了。

---

## 二、清掉的冗余（8 处）

都是“能跑、但多此一举”的东西，删掉不改变任何行为：

| # | 位置 | 问题 |
|---|---|---|
| 1 | `runtime.py` | for-else 分支里的 `answer = ""` —— 能进 else 说明一次都没 break，`answer` 必然还是初始值 |
| 2 | `runtime.py` | `_run_one_tool` 返回三元组，调用方只用两样，那个 `error` 内部已记进 trace → 改成 `tuple[str, bool]` |
| 3 | `context.py` | `build(extra_system=...)` 全项目没人传 → 参数、分支、注释一起删 |
| 4 | `context.py` | `_summarize()` 名不副实：它不调模型、只统计拼串 → 改名 `_build_note` |
| 5 | `tools/registry.py` | `dispatch` 里的函数内 import，注释写“避免循环依赖”，其实没有循环依赖 → 提到文件顶部 |
| 6 | `tools/registry.py` | `dispatch` 的 docstring 说“未注册的名字不抛异常”，代码实际是 `raise ToolError` → 改文档 |
| 7 | `llm/parser.py` | `from typing import Any` 全文没用到 → 删 |
| 8 | `memory.py` | `recall(session_id=...)` 收了参数但函数体从没用过，读起来像“按窗口过滤”其实不是 → 删参数 |

第 8 条是写 README 的 memory 一节、核对“召回是否按 session 过滤”时才发现的。

---

## 三、新发现的（1 条，先不修）

### 1. 同一件事记两遍 → 记忆里变成两条

- **现象**：`memory.json` 里同时存在「用户住在广州。」和「用户住在广州」。
  召回时两行一起拼进 system prompt，白占 token，读起来也像没想清楚。
- **怎么发现的**：**真机连着让它记同一件事**（第二次只是多打了个句号），
  文件从 2 条变成 3 条。回头读代码，`MemoryStore.add` 的判重是
  `item.text == text.strip()`——差一个句号就不相等，而模型每次生成的措辞本来就带随机性。
- **为什么不修**：改起来只要几行，但要先踩到两个条件：同一件事被记两次，且两次标点不同。
  真机上模型看到召回内容后通常**根本不会再调用** `remember`（这一轮实测 `工具调用 0 次`），
  所以这个坑并不常见。最小 agent 不为它加一层归一化规则——**知道有这回事就够了**。
- **以后要修的话**：在 `add` 里加一个 `_normalize(text)`，`strip()` 之后再
  `rstrip()` 掉 `。.！!？?，,；;、` 再比较；**只收敛首尾，正文一个字别动**，
  否则「用户住在广州」和「用户住在上海」会被误并成一条。
  `tests/test_memory.py` 补三条用例（差句号算一条、差首尾空白算一条、正文不同仍是两条）即可。

---

## 四、明确不修的（6 条）

取舍也是设计的一部分，写清理由比假装完整更可信。

### 1. 工具超时只放弃等待，不取消执行

Python 杀不掉线程。强杀可能留下写一半的文件，比让它跑完更危险；换进程要序列化参数和结果，
笔试规模不划算。**接真正的网络工具时要改成异步任务模型。**

### 2. 压缩只保留最近窗口，不累积历史摘要

摘要要额外调一次模型，成本和失败面都大；题面只要求“基础压缩”。
几百轮的长对话需要升级为分层摘要。

### 3. 压缩每次 run 只做一次

单次 run 最多 8 轮，增量可控。中途复查会引入“什么时候查”的判断，收益不抵复杂度。

### 4. `additionalProperties: false` 只是提示，接口并不强制

没开 OpenAI 的 `strict: true`。真正的拦截靠 `Tool.execute` 里对多余参数的显式拒绝
——**两处成对，缺一不可**：schema 声明让模型知道，显式拒绝兜住不听话的模型。

### 5. 参数校验错误里带着元组括号

实际输出是 `('expression',)：Field required`，而不是 `expression：Field required`。
模型读得懂，只是把 Python 的内部表示漏了出去。**这是文案问题，不改行为，所以留着。**

### 6. `/trace` 里工具步骤的耗时记为 0

`steps` 里 `kind="tool"` 那一条的 `elapsed_ms` 恒为 `0.0`，真实耗时在
`tool_calls[].elapsed_ms` 里。两处不一致，读日志的人会以为工具不花时间。
**可以 1 行补上，暂时留着并在此写明。**

---

## 怎么复现这些验证

```powershell
pytest   # 185 条，不需要 API key
```

真机演示（需要 `.env` 里配好 key）：

```powershell
python -m agent_harness --session w1
> 帮我记一条待办：给客户回邮件
> (18+24)*3 等于多少
> /trace
> /exit
```

其中第 3 条（`/list` 假 session）、第 4 条（`/switch` 静默新建）必须**真跑**才能看见，
单元测试在实现之前根本抓不到它们。
