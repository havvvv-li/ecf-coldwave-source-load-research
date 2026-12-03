from pathlib import Path
import json,shutil,hashlib,gzip,re,zipfile
import pandas as pd
REPO=Path(__file__).resolve().parents[2];H=REPO/'historical';B=H/'review_bundle/ECF_HISTORICAL_REVIEW_BUNDLE_V1';W=Path(__file__).resolve().parent
source=pd.read_csv(B/'SOURCE_ASSET_MANIFEST.csv').fillna('')
# Retain preparation/recovery code, current explicit V2 authorization and reproducibility result.
code=B/'archive_preparation';code.mkdir(exist_ok=True)
for f in ['build_archive.py','write_review_tools.py','audit_sources.py','complete_metadata.py']:
    shutil.copyfile(W/f,code/f)
for name in ['recover.py','verification.json','write_summary.py','normalize_release.py']:
    p=REPO/'runs/ECF_HISTORICAL_ASSET_RECOVERY_20261203'/name
    shutil.copyfile(p,code/('V1_'+name))
auth=Path('C:/Users/fudih/.codex/attachments/f05b29a4-48cf-4f9e-ba14-daeaff8a46bf/已粘贴的文本.txt')
shutil.copyfile(auth,H/'ARCHIVE_AUTHORIZATION_V2_20261203.md')
shutil.copyfile(W/'independent_recompute/VERIFICATION.json',B/'INDEPENDENT_RECOMPUTATION_VERIFICATION.json')
# Checks for actual credential formats, not generic variable names in legitimate source code.
pattern=re.compile(r'gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{50,}|sk-proj-[A-Za-z0-9_-]{30,}|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----')
hits=[]
for row in source.drop_duplicates('archive_path').itertuples():
    p=REPO/row.archive_path
    ext=Path(row.original_filename).suffix
    if ext in ('.py','.json','.md','.csv','.log','.txt','.patch'):
        data=gzip.open(p,'rt',encoding='utf8',errors='replace').read() if row.encoding=='gzip' else p.read_text(encoding='utf8',errors='replace')
        if pattern.search(data):hits.append(row.source_asset_id)
assert not hits,hits
# All publication files below GitHub ordinary Git's 100 MiB limit. Store gzip payloads instead of LFS pointers.
files=[p for p in H.rglob('*') if p.is_file()]
assert all(p.stat().st_size<100*1024**2 for p in files)
assert not any(p.suffix=='.env' or p.name.startswith('.env.') for p in files)
large=sorted(files,key=lambda p:p.stat().st_size,reverse=True)[:8]
size=dict(max_file_bytes=large[0].stat().st_size,max_file=large[0].relative_to(REPO).as_posix(),credential_pattern_hits=0,git_lfs_used=False,
          storage='ordinary Git, original large CSV/JSON lossless gzip, SHA256-deduplicated payloads',source_records=len(source),unique_source_payloads=source.archive_path.nunique())
(B/'STORAGE_AND_SAFETY_AUDIT.json').write_text(json.dumps(size,indent=2)+'\n',encoding='utf8')
(H/'.gitignore').write_text('!assets/**\n!review_bundle/**\n',encoding='utf8')
(H/'ARCHIVE_POLICY_V2.md').write_text("""# 历史资产 V2 发布范围

本目录按研究者 2026-12-03 的 V2 明确授权发布原始科研复核资产。范围含预测与真值、Checkpoint、源码、冻结配置、训练日志、生成池、诊断及图件。该授权针对本历史专题，原有冻结文件与活动 ESDF 代码沿用原记录。

原始资产使用 SHA256 寻址去重。同内容多次引用时只保存一份。较大 CSV/JSON 使用无损 gzip，解压后 SHA256 绑定原始字节。所有文件低于普通 Git 单文件上限，本版无需 LFS，避免仅提交指针。标准化全表和分表分别满足整体处理与 GitHub 工具分块读取需求，均为必要复核入口。

保留原 11 月 22 日 ZIP，不改历史六份报告的既有记录。该批历史文档中的“仅本地/发布失败”描述发生于 V1；本次实际发布状态以 V2 收尾报告和远端回读证据为准。未纳入无关项目、凭据、论文原件或十二月 Final Test。
""",encoding='utf8')
coverage=[]
for g,methods,checkpoints in [('A3','A0|A3',4),('O4','A3|O4',2),('H2_H3','O4|H1|H2|H3-Static|H3-Dynamic|H4',10),('AUG','F0|F1|F2|W0|W1|W2',12)]:
    subset=pd.read_csv(B/'POINTWISE_PARTITIONS.csv').query('experiment==@g')
    assert set(subset.domain)=={'Cold-Val','Ordinary Val'} and set(subset.seed)=={42,3407}
    coverage.append(dict(experiment=g,methods=methods,seeds='42|3407',domains='Cold-Val|Ordinary Val',pointwise_rows=int(subset.rows.sum()),final_checkpoint_records=checkpoints,config_sources='FROZEN_SOURCE_VERIFICATION.csv',status='COMPLETE'))
pd.DataFrame(coverage).to_csv(B/'COVERAGE.csv',index=False)
# No prediction intervals and no author's MS-CGDM experiment are fabricated.
(B/'MISSING_ASSETS.md').write_text("""# 已知缺口

- 未找到 MS-CGDM 作者正式源码、作者模型权重或本项目正式复现实验。归档中的方法对照仅支持文献关联。
- 功率量纲、倍率和设备额定容量仍需原始计量元数据认证。源功率数值未改动。
- P1/P2 冻结逐点输出未提供预测区间和同体系 Persistence 结果，未构造替代值。
- 本轮要求的 A3/O4/H2/H3 双 seed、双域、权重及配置、生成 36 条轨迹、六组下游增强、原始诊断 ZIP 均已找到并归档。存储限制未导致核心资产遗漏。
""",encoding='utf8')
print(json.dumps(size,indent=2))
