# 赤峰ESDF v2训练前审阅包

任务 CHIFENG_ESDF_FINAL_PRETRAIN_REVIEW_V2_20261107。该目录独立于原27文件包，复现VE/score、四层双分辨率U-Net和PC机制。单日三目标属于赤峰适配。方案B仍为候选，正式训练、真实生成和下游预测需相应批准。

按复现矩阵、差异表、公式、U-Net结构、训练验证协议、ECF与预测交接、合成数据契约及evidence验收预算顺序审阅。PREFLIGHT.json与DATA_MANIFEST.json是v1已通过的只读预检证据，本轮重新核对授权日计划与哈希。真实数据尚未拟合Scaler或模型。

## 现有环境与验收命令

使用现有Python 3.10 / torch 2.2.2+cu121环境，依赖NumPy、SciPy及标准库。已有测试输出随包保留。解析测试 `acceptance.py`，接口测试 `interface_test.py`，GPU单次基准 `acceptance.py --benchmark`。合成生成/评价命令如下，输出目录要求新建。

```powershell
$esdfPython = '[本机路径已移除]
& $esdfPython -B generate.py --dry-run --count 1 --out evidence/check_dry_run
& $esdfPython -B evaluate_synthetic.py --dry-run --generated evidence/check_dry_run --out evidence/check_dry_run_quality.json
```

## 共同冻结后的正式命令

从本目录运行。审批JSON由研究者在共同冻结后提供，结构为 `{"status":"RESEARCHER_APPROVED_FORMAL_TRAINING","identity":{...}}`。identity用下列命令输出，绑定config、源码和manifest。本包未创建批准文件。

```powershell
Set-Location '[本机路径已移除]
$esdfPython = '[本机路径已移除]
$esdfApproval = 'FORMAL_APPROVAL.json'
$esdfRun = '[本机路径已移除]
& $esdfPython -B -c "from train import identity; import json; print(json.dumps(identity(), indent=2))"
& $esdfPython -B train.py --approval $esdfApproval --run $esdfRun --component denoiser --variant M0
& $esdfPython -B train.py --approval $esdfApproval --run $esdfRun --component classifier --reuse-cache
& $esdfPython -B train.py --approval $esdfApproval --run $esdfRun --component denoiser --variant M1 --reuse-cache
```

恢复对应组件时追加 `--resume`。要求最新检查点、缓存和SHA均一致。正式生成使用独立审批JSON，字段status为RESEARCHER_APPROVED_FORMAL_GENERATION，identity同训练代码身份，artifacts为选定M0/M1.best.pt、classifier.best.pt和cache.json的文件名到SHA映射，另含strength、count、seed。生成默认按9条批组织36条，增强按固定前缀。

```powershell
& $esdfPython -B generate.py --run $esdfRun --approval GENERATION_APPROVAL.json --variant M0 --strength 5 --count 36 --seed 2 --out generated_m0_lambda5
& $esdfPython -B evaluate_synthetic.py --run $esdfRun --generated generated_m0_lambda5 --out quality_m0_lambda5.json
```

预测增强接口在augmentation_adapter.py。已核查的历史168小时契约单日产生0窗。15分钟H=1要求另提供经批准的实际特征契约和真实Train预测Scaler。当前不以合成夹具特征作为正式预测定义。

固定资料为Lu正文PDF SHA256 636bf4dc72f4b631b86d80bfe23afa1ed6b8a7ac6de71c6197c4c2094ad9e6ca、Supplementary PDF SHA256 d183f088b81572f14ecc805436fa83b81fc2361cd0dfc5226a25962a448f6056、官方提交0036608424c12597a4dbebf564842593831d0b54及既有ECF一致性报告。新包只含合成数值证据和真实授权日元数据。原v1 ZIP SHA256 18c7feed907a9db36c0b64bdfb7d44074031136841947889cfc015554cbc513b经复核保持一致。
