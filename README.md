# HuD04：站立监督失效诊断版代码

基于提交 `d0a40269d74cc8450c6ab3aa5d0c4b0793a60176` 集成只读诊断，
不是原始提交的逐字节副本，也不是已经验证有效的训练修复。
实际新提交由发布回执和完整代码 ZIP 的外部校验信息固定。

## 本次改动

- 教师控制环境出现 `-1` 监督时，在原有异常退出前记录失效现场。
- 保存三类追踪误差及其阈值、基础/观测/重算路由、环境分组、帧号、
  片段号、episode 长度、上一转换与重置线索、root 状态和参考姿态。
- 保留停止保护；即使诊断写入失败也继续抛出原异常。
- 不改阈值、不将 `-1` 改回有效教师编号、不使用备用动作、不自动重试。
- 优化器、原始学生加载、教师预检、最终权重校验和预算主逻辑保持不变。

原函数会将追踪失效的有效基础教师编号标成 `-1`；已在 CPU 合成状态上
分别复现位置、姿态、指定肢体误差触发。514 的具体触发条件仍未知。

## 固定资产

继续使用已上传的 `/personal/hud04-standing-assets-v1.zip`，不需重传。
大小 1345553281 字节，SHA256：
`b25c67b4fe38ce36a4dc5d791b35d10045abe49ebff266e0998c52e4fba348a0`。

资产仍含原始 3686-update 学生、五教师、机器人/地形资产、原 train/eval、
站立数据及离线依赖。启动时先验证全部固定资产，再复制本提交的训练补丁。
不会将旧资产中的基础代码当成本次可变补丁。固定资产和旧代码发布均不改写。

## 启动与授权

优先使用新发布的完整小代码 ZIP，以其中 `zip_code_entry.py` 为入口。
必须使用新 ZIP 对应的清单 SHA 和新提交，不能沿用 v1 的校验值或旧修补 ZIP。
Git 方式仍可使用 `personal_storage_entry.py`，但不承诺它解决之前的 Git 启动失败。
只检查资产可运行 `personal_storage_entry.py --assets-path /personal/hud04-standing-assets-v1.zip --check-only`。

任何训练均需新的明确授权、真实任务 ID 和新鲜提交时间；不重用任务 514 的一次性授权。
限制仍为单卡、20 环境、最多 1000 次完整追加更新及原始时钟保护，不自动重试。
源学生仍是权重续训加新 Adam，不恢复原优化器、RNG 或轨迹状态。
这不是可用于硬件控制的已验证模型，也未进行技能评估。

## CPU 测试

先将 `HUD04_CPU_ASSET_ROOT` 指向已验证固定资产的解压根目录（其下有 runtime/），
再在本目录以本目录和 standing_patch/ 为 PYTHONPATH 运行 unittest。
`test_invalid_supervision.py` 使用 `delivery/BASE_STANDING_NATIVE.py` 保留的原始函数作对照。
`delivery/ROUTE_DIAGNOSTIC_VALIDATION.json` 记录集成前 136 项 CPU 回归结果；
完整 ZIP 的发布记录另外列出最终打包、入口、资产加载与全部测试结果。
旧 `delivery/CPU_VALIDATION.json` 是基线历史记录，不是本版本的新验证结论。