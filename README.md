# HuD04 standing continuation — delivery, not a training result

本仓库按所有者于 **2026-12-15 06:42:51 UTC** 的明确许可公开本次训练交付所需代码、数据与原学生权重。
不包含账号密钥、临时签名 URL 或云服务凭据。

## 初次交付快照（commit e73c24f）

- 原学生完成 **3686 次更新**；`inputs/formal_final_3686.pt` 是该原始文件，**不是新训练的学生**。
- 续蒸馏适配层之前的 **73 项 CPU 测试通过**，原记录在 `standing_patch/`。
- 本次输入准备入口已在 CPU 上实际完成：18 个原始分片校验、三份完整输入校验、安全解压和内部清单校验、生成16个仅来自训练集的驻留参考；生成文件 SHA256 与既定 pin 一致。
- **尚未提交 Flux 任务、未启动 GPU、未产生新的原生训练权重。**
- 这不是可直接启动的完整 Flux 作业。Flux bootstrap、可独立回读核验的结果回传、平台启动/释放阶段的限时边界尚待接通。

## 文件

| 路径 | 用途 |
| --- | --- |
| `standing_patch/` | 数据生成、采样、原生算法适配、配置、限时父进程、原生子进程、测试及历史CPU准备记录 |
| `inputs/formal_final_3686.pt` | 原始学生 checkpoint，45,006,507 bytes；不得当作新训练结果 |
| `delivery/original-shard-manifest.json` | 已有原始公开数据/运行时分片的顺序、长度与 SHA256 |
| `delivery/USER_APPROVAL_SCOPE.json` | 本次公开范围、已批准的单任务计算上限及尚未解决的启动条件 |
| `delivery/PUBLIC_FILE_MANIFEST.json` | 本次交付文件长度和 SHA256 |
| `delivery/CPU_INPUT_REASSEMBLY.json` | 新输入准备入口的实际本地CPU重建记录；不是远端下载或GPU证据 |
| `prepare_runtime.py` | **仅准备输入，不安装依赖、不训练、不提交任务** |

`standing_patch/PROPOSED_PLAN.json` 与原准备清单保留当时 `execution_approved=false` 的历史记录；
它们不是后续人类批准的撤销。预算批准见 `delivery/USER_APPROVAL_SCOPE.json`，但仍不能替代任务专属绑定及启动检查。

## 固定来源与文件身份

原始代码、五位教师、运行时和训练/验证动作分片：
`https://github.com/zhu7136/1021php/tree/f081930601da63212522b4165489ddb24a29cf96`。
不重复上传已存在的约810MB原始输入。入口只从该固定 commit 获取清单指定的公开分片，不需要 GitHub token。

原 checkpoint SHA256：
`e4e92fd80abacc3023339dd379d48e3f7eee64eb63ff84928cf0c6e5a795d3af`

合成训练动作 SHA256：
`27c61b835955eee562d686d4610969dfff80009b2cbe3c3103dae5eb07816b02`

原训练集224条/136606帧的全部数据前缀保留；增加16个501帧、50Hz驻留参考后为240条/144622帧。
原验证集不变；驻留参考动态可行性和候选学生能力还没有被原生仿真确认。

## 输入准备示例

环境需要 Python >=3.11 与 NumPy。这个命令只准备输入，不执行训练：

```bash
python prepare_runtime.py --work ../hud04-prepared-inputs --max-preparation-seconds 600
```

`--work` 必须是不存在、且在仓库外的新目录。下载不重试；先检查分片与整包、解压路径及内部清单，
再生成驻留参考和复制原学生。每一步均受同一输入准备计时限制。
该准备过程的本地离线分片路径已实际验证；**远端worker下载速度和目标镜像导入仍未验证**。

## 已批准但未执行的实验

一次 Flux 任务、1张4090D24GB、20环境、原3686权重初始化、全新Adam，最多追加1000完整更新，失败不自动重试。
前置检查与训练必须在同一个有界任务中。先做16参考的教师检查，失败则不进入学生优化。
后续候选还需留出集闭环验证，不能将监督损失下降视为站立或五技能保持的证明。

用户请求总计90分钟；现有父进程5400秒限制从worker入口起算，**不能证明平台提前拉代码和资源释放也在90分钟内**。
未解决这个边界前，本仓库不承诺总计费90分钟已受平台强制限制，也不自动启动计费任务。

## 启动接入更新（2026-12-15 06:52 用户要求自行接通并启动）

新增 `flux_bootstrap.py`：同一任务内完成固定提交校验、公开输入准备、离线增量依赖安装、
运行时清单、原生预检、16参考教师资格检查和最多1000次学生完整更新。并未新增另一轮GPU诊断。
原始3686权重初始化、全新Adam、20环境、1张4090D、零自动重试不变。

时间实现改为**提交时刻起的绝对UTC边界**：平台排队/拉取造成的延迟会减少可执行时间，
而不是在worker启动后重新获得90分钟。入口在第80分钟前强制退出，原生过程更早软停止/保存，
给平台产物上传、停止和资源释放留出至少10分钟。外部观察器在第82分钟对仍运行的本任务调用正式停止API。
这是保守的应用/操作边界，**不是平台账单硬封顶保证**；平台释放延迟与最终费用仍须独立核对。
不复用旧任务，不创建第二个付费任务，不因失败或排队自动重试。

结果使用 Flux SDK 的 `.pt` 文件扫描回传路径，不向worker下发GitHub、Flux或W&B账号密钥。
`standing_result_bundle_TASK_....pt` 是包含tar.gz结果与SHA256的安全张量容器，**不是策略checkpoint**。
真正的候选checkpoint在容器的结果包内；外部观察器必须通过 `task model list` 获取本任务对应文件、
独立下载、`torch.load(..., weights_only=True)` 并验证整个容器、包内清单、计数和候选权重。
本地封装成功只标记 `external_readback_pending`，不标记远端上传成功或训练验收成功。

`standing_patch/PREPARATION_MANIFEST.json` 和原CPU日志是早期快照，不用于校验新增入口；
最新代码身份使用 `delivery/PUBLIC_FILE_MANIFEST.json` 与任务固定Git commit。
启动前还需验证当前可用的 Flux 资源、镜像、单任务草稿读回与结果下载连通性。