# 预检范围与证据继承

真实预检只解码白名单295个目标日的授权字段。只对固定 B2 ZIP、日结果和候选表做字节级 SHA，标签解码前按日期过滤。方案B的 Final Test 补集只以日期区间与排除规则表达。逐日前缀证据以时间索引生成，不使用封存温度、功率或标签。v2 ZIP 和初版 v3 ZIP 保持独立存放，哈希登记在模型身份清单。

evidence/BASELINE_V3_SYNTHETIC_TEST.log 与 BASELINE_V3_REAL_PREFLIGHT.json 是历史版本证据。GPU_RESOURCE 与 GPU_PC_TRACE 是初版 v3 最大 L 实测，GPU_SHARED_NOISE 是本版新增实测。SYNTHETIC_TEST.log 为本版定向回归，REAL_PREFLIGHT.json 为本版只读预检。预测、生成和扩散的测试夹具均为合成数据。

桌面 Wang PDF 和 Zhang PDF 留在原位。论文页码与 SHA 见复现矩阵。作者实现缺失仅限制对外部实现的认证。

