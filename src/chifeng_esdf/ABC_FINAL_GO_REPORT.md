# ABC 最终启动报告 · 2026-11-08

**ABC_PIPELINE_READY_FOR_RESEARCHER_APPROVAL**

一次批准、一条命令连续执行 A＋B＋C。定向合成验收覆盖非法授权、A→B→C 接续、12组完整性与配对、动态哈希、故障恢复、重复运行与损坏拒绝。真实数据只读核验保持12月1日起封存。当前未发现执行阻断，尚待研究者明确批准。阶段D没有自动调用，须另行审阅批准。

典型规划约3–6小时，建议预留7小时45分钟。耗时依据为既有 L=96 合成 PC 测量、本轮有限梯度与 I/O 实测和外推。尚无真实训练墙钟。

从本地仓库的 src/chifeng_esdf 目录运行。批准文件置于输出根之外，使用待审模板中的根目录与完全相同的实验范围。下列环境变量指向本轮已核验原件，批准后执行：

```powershell
$env:ECF_LOCAL_INPUT_ROOT = 'D:/codex code/ECF_DATA_ROOT/results'
$env:ECF_CHIFENG_WORKBOOK = Join-Path $env:USERPROFILE 'Desktop/chifeng1.xlsx'
& 'D:/ProgramData/anaconda/envs/pytorch/python.exe' -B run_abc.py --approval abc.approved.json --root ../../runs/esdf_l96_abc
```

恢复时保留同一批准和输出目录，命令追加 --resume。完成报告在 ../../runs/esdf_l96_abc/quality/quality.json。
