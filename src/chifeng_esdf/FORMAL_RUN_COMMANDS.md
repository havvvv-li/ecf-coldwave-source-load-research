# 正式执行命令和审批范围

执行须符合 RESEARCH_DECISION_LEDGER.md。先共同确认顺序候选边界和统一预测候选配置；最终 L 从完整对照共同审阅后显式填写。当前禁止开放封存历史。

以下仅供共同审阅后执行。从本包目录运行，原始工作簿和 B2 资产需保持原位。

```powershell
$python = '[本机路径已移除]
& $python -B preflight.py
& $python -B acceptance.py
& $python -B test_v3.py
& $python -B bench_shared_noise.py
```

每阶段用 approval_template.py STAGE --scope @SCOPE.json 输出待审身份。研究者共同确认后提供对应 JSON，status 为 RESEARCHER_APPROVED_ 加下列阶段名，保留 identity 和 scope。任何绑定文件变化都需重新审阅。

| 阶段 | scope |
|---|---|
| FORECAST_SELECT | partition_scope=CHRONOLOGICAL_COLD_VAL_CANDIDATE |
| FREEZE_L | selection_sha256、forecast_scaler_sha256、共同选定的整数 length |
| DIFFUSION_TRAINING | selection_sha256、freeze_sha256、length |
| GENERATION | artifacts、selection_sha256、freeze_sha256、length、seed、strength、variant、count=36。artifacts 是对应 M0.best.pt 或 M1.best.pt、classifier.best.pt、diffusion_scaler.json、diffusion_samples.json 的文件名→SHA |
| QUALITY | generated_manifests 按 λ0、5、10 排列的 samples.json SHA |
| FORECAST_AUGMENT | partition_scope=CHRONOLOGICAL_COLD_VAL_CANDIDATE、length、selection_sha256、freeze_sha256、generated_manifests 按种子3407、42排列的 samples.json SHA |

用 Get-FileHash -Algorithm SHA256 并转小写获取 SHA。每个种子、模型和 λ 另作批准范围，目录不复用；两扩散模型共用同一种子分类器。

```powershell
$forecast = 'runs/forecast'
$selection = "$forecast/selection.json"
& $python -B forecast_train.py select --approval forecast_select.json --run $forecast
# 共同冻结推荐 L 后，每个种子执行对应三组件。下面示例为 3407。
$seed = 3407
$run = "runs/diffusion_$seed"
$common = @('--freeze','freeze_l.json','--selection',$selection,'--seed',$seed,'--run',$run)
& $python -B train.py @common --approval diffusion.json --component denoiser --variant M0
& $python -B train.py @common --approval diffusion.json --component classifier
& $python -B train.py @common --approval diffusion.json --component denoiser --variant M1
# 每个 λ 使用独立批准，示例为 M0 和 λ5。
& $python -B generate.py @common --approval generate_M0_3407_g5.json --variant M0 --strength 5 --out runs/M0_3407_g5
& $python -B evaluate_synthetic.py --approval quality_M0_3407.json --lambda0 runs/M0_3407_g0 --lambda5 runs/M0_3407_g5 --lambda10 runs/M0_3407_g10 --out runs/quality_M0_3407.json
# 增强组合经质量结果审阅后绑定，下面 M0 / λ5 仅为命令示例。
& $python -B forecast_train.py augment --approval forecast_augment.json --freeze freeze_l.json --selection $selection --generated-3407 runs/M0_3407_g5 --generated-42 runs/M0_42_g5 --run $forecast
```

训练中断恢复在原命令上追加 --resume，保留同一目录、代码、配置、批准、种子和数据。生成结果仅在审批范围、manifest 和样本 SHA 一致时复用，质量报告使用新文件名。正式入口无 Final Test 读取选项。
