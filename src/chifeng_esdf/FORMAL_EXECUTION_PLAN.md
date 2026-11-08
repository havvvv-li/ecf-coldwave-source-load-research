# L=96 正式执行计划

首选使用 [ABC 最终启动报告](ABC_FINAL_GO_REPORT.md) 的一次批准、一条命令。以下 A、B、C 独立命令保留给明确单独审批的兼容场景，不是 ABC 的前置或中间审批。D 仍独立。

在 src/chifeng_esdf 目录运行。使用原位 Python 3.10 + torch 2.2.2 CUDA，设置 ECF_LOCAL_INPUT_ROOT 为既有 B2 results 目录，ECF_CHIFENG_WORKBOOK 为获授权的原工作簿。任何正式命令之前，研究者分别批准对应阶段。APPROVAL_PENDING.json 的状态是待审。

## A 配置及核心训练

使用 approval_template.py ESDF_SETUP_FREEZE 生成待审身份，批准文件命名 setup.approved.json。DIFFUSION_TRAINING scope 包含 length=96、freeze_sha256（该批准文件 SHA256）、seeds=[3407,42]、components=["M0","M1","classifier"]。批准文件命名 core.approved.json。各阶段 approval 的 status 为 RESEARCHER_APPROVED_ 加对应阶段名。

```powershell
$py='D:/ProgramData/anaconda/envs/pytorch/python.exe'
& $py -B run_core.py --freeze setup.approved.json --approval core.approved.json --root ../../runs/esdf_l96
```

恢复原输出目录，命令追加 --resume。结果在 ../../runs/esdf_l96/seed3407 与 seed42。逐轮记录、best/latest、折检查点、折 Scaler 与选轮报告均保留。

## B 配对生成

对 variant∈M0/M1、seed∈3407/42、g∈0/5/10 执行，每组合批准一次。GENERATION scope 为 length、seed、strength、variant、count=36、freeze_sha256 与 artifacts。artifacts 用文件名映射到训练目录对应的去噪器 best、classifier.best.pt、diffusion_scaler.json、diffusion_samples.json、classifier_internal_validation.json 的 SHA256。

```powershell
& $py -B generate.py --freeze setup.approved.json --approval generation.M0-3407-g5.approved.json --run ../../runs/esdf_l96/seed3407 --variant M0 --seed 3407 --strength 5 --out ../../runs/esdf_l96/generated/M0-3407-g5
```

已存在组合仅在身份与哈希一致时复用。

## C 质量评价

QUALITY scope 包含 freeze_sha256 与 generated_manifests。后者为按 variant（M0,M1）、seed（3407,42）、λ（0,5,10）内层顺序排列的12个 samples.json SHA256。

```powershell
& $py -B evaluate_synthetic.py --freeze setup.approved.json --approval quality.approved.json --generated-root ../../runs/esdf_l96/generated --out ../../runs/esdf_l96/quality.json
```

## D 固定 TCN 增强

研究者审阅后批准同一模型/λ在两种子下的产物，使用 ABC 批准文件作为 --freeze 时，仍须另外提供 D 批准。FORECAST_AUGMENT scope 含 partition_scope（config.json）、length=96、freeze_sha256 和按种子顺序的两个 samples.json SHA256。以下 M0/λ5 为命令示例。

```powershell
& $py -B forecast_train.py augment --freeze setup.approved.json --approval augment.approved.json --run ../../runs/esdf_l96/forecast --generated-3407 ../../runs/esdf_l96/generated/M0-3407-g5 --generated-42 ../../runs/esdf_l96/generated/M0-42-g5
```

恢复追加 --resume。ForecastScaler 首次仅用真实 Train 拟合并锁定，全部24臂共享。运行结果与身份在对应阶段目录。未获得相应批准不执行。
