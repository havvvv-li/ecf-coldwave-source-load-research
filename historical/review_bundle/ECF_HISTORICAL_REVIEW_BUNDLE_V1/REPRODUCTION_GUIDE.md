# 独立复核

包内脚本读取固定 CSV/NPZ，需要 Python、numpy、pandas。图重绘另需 scipy、matplotlib、Pillow。

~~~powershell
python -B historical/review_bundle/ECF_HISTORICAL_REVIEW_BUNDLE_V1/recompute.py --output runs/review_recomputed --verify-assets
python -B historical/review_bundle/ECF_HISTORICAL_REVIEW_BUNDLE_V1/restore_originals.py --output runs/restored_history --group DIAG
python -B runs/restored_history/runs/GENERATIVE_AND_FORECAST_DIAGNOSTIC_20261122/07_REPRODUCIBILITY/diagnostic_scripts/generation.py
python -B runs/restored_history/runs/GENERATIVE_AND_FORECAST_DIAGNOSTIC_20261122/07_REPRODUCIBILITY/diagnostic_scripts/forecast.py
~~~

recompute.py 不导入生产模型。restore_originals.py 恢复原件，已有文件时校验 SHA256。去掉 --group 可恢复全部原件。原训练入口只供身份审阅。

SOURCE_ASSET_MANIFEST 中 archive_path 相对仓库根。小文件 identity，大表 gzip；解压后的 SHA256 与原件一致。同字节只存一份。原件中的历史本地路径原样保留，使用 manifest 映射定位。

GitHub 读取工具先读 TARGET_METRICS、JOINT_METRICS、WCSL_GENERATED_TRAJECTORIES 和 SOURCE_ASSET_MANIFEST，再按 POINTWISE_PARTITIONS 索引读取完整分表。大 CSV 可指定行范围。
