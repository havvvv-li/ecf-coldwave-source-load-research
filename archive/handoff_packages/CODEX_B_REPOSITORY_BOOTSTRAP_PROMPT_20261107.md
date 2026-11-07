# Codex B执行指令：建立并发布ECF科研私有GitHub仓库

请先完整阅读随本指令提供的：

`ECF_GITHUB_REPOSITORY_BOOTSTRAP_TASKBOOK_20261107.md`

本轮不是重新开发ESDF模型，而是一次完整的科研档案库初始化与资产迁移任务。任务书是唯一执行依据。

## 目标

建立独立Private仓库：

`havvvv-li/ecf-coldwave-source-load-research`

将已审核的研究背景、决策登记、v2/v3交付、源码、测试、协议、非敏感审计证据和新对话接续入口整理后上传。建立可持续的目录、分支、Tag、PR、资产哈希和Codex工作状态管理制度。

## 关键输入资产

优先在本地按文件名定位并复核：

-   `09_CHIFENG_ESDF_V3_RECONCILED_20261107.zip`
    SHA256：`7ce2d3db9cfa5a36a97b7d33e9fd85387c58c8a0f8411d90a4b50279cad18203`
-   `07_CHIFENG_ESDF_FINAL_PRETRAIN_V2_20261107.zip`
    SHA256：`50e0ec1ad0cbfdba7046605a43af6e6b4b08dc15585f8b2c42a9aa63959079b3`
-   `ecf_b2_formal_20261106.zip`
    SHA256：`48379ff997df5f5d245d314e3b0f661ad7f9a026e70ca38378feb33cfe5e7b0c`
-   `CHIFENG_COLD_DAY_VALIDATION_CANDIDATES_v1.csv`
    SHA256：`6a6af5b78749ade411bb4068379498ac6c4bff23294f2d32a316f902bfcb4094`
-   `CHIFENG_ESDF_RESEARCH_CONTINUATION_20261107.zip`
    按实际文件复核，不得猜测SHA。

已知v3本地目录：

`[本机路径已移除]`

已知工作根目录：

`[本机路径已移除]`

其他文件路径必须通过本机有限范围搜索定位；找不到就登记为缺失，不得伪造。

## 执行要求

1.  先读任务书，再盘点文件；不得先git init或直接全量复制。
2.  核验GitHub
    CLI登录身份。预期Owner为`havvvv-li`，因为现有COLDWAVE仓库属于该Owner。若当前认证账号不匹配，停止创建并报告，不得换账号创建。
3.  检查目标仓库是否已存在。若存在，先审计，禁止覆盖或删除。
4.  在独立目录 `[本机路径已移除]`
    建立本地暂存区，不得在旧仓库或ECF_DATA_ROOT根目录直接初始化。
5.  逐文件检查ZIP内容、真实数据、Test数据、密钥、个人路径、第三方代码和许可证。
6.  创建 `ASSET_INVENTORY.csv` 和SHA256清单。
7.  原始真实气象/源荷工作簿、Test数据、逐行真实数值、私密身份映射、模型权重、密钥、无授权第三方源码不得上传。
8.  B2全量ZIP必须逐文件审查；不确定时只上传非敏感汇总报告和manifest，不得直接上传整个ZIP。
9.  v2/v3快照保留原始内容和SHA256，不得在迁移时修改。
10. 建立任务书规定的目录结构及根目录四个治理入口：
    -   `LATEST_RESEARCH_STATE.md`
    -   `RESEARCH_DECISION_LEDGER.md`
    -   `CODEX_WORK_STATUS.md`
    -   `DECISION_CHANGELOG.md`
11. 当前v3状态必须为`READY_FOR_REVIEW`，Codex
    B状态为`V3_RECONCILIATION_COMPLETE / READY_FOR_JOINT_REVIEW / NO_FORMAL_TRAINING_AUTHORIZATION`。
12. 创建Private仓库，上传审核通过资产，建立main、`research/chifeng-esdf-active`和Tag
    `handoff-20261107-v3-ready-for-review`。
13. 建立轻量GitHub
    Actions，只运行纯合成/CPU单元测试，不读取真实数据，不训练、不生成。
14. 从远端独立clone，逐项核对关键文件和SHA256。
15. 检查GitHub连接器能否访问新仓库；若需要用户在连接设置中授权，明确记录，不要声称已完成。
16. 交付仓库URL、Commit、分支、Tag、文件清单、审计报告、SHA256、远端回读结果及新对话启动指令。

## 不得做

-   不得Public；
-   不得覆盖已有仓库；
-   不得上传原始真实数据、Test数据、密钥；
-   不得将未经许可的论文PDF或第三方源码上传；
-   不得修改B2、v2、v3原始快照；
-   不得修改旧COLDWAVE/G05；
-   不得启动真实训练、正式生成或预测拟合；
-   不得读取Final Test数值或标签；
-   不得将v3标记为FROZEN；
-   不得伪造缺失文件、哈希或验证结果。

完成后停止，等待ChatGPT和研究者在新对话中审阅v3。

最终状态：

`PRIVATE_REPO_CREATED / INITIAL_ASSETS_PUSHED / REMOTE_CLONE_VERIFIED / SHA256_VERIFIED / CONTINUATION_ENTRY_READY`

若连接器访问需要用户操作，另标记：

`CHATGPT_CONNECTOR_ACCESS_PENDING_USER_ACTION`
