from pathlib import Path
import pandas as pd
P=Path(__file__).resolve().parents[1]
a=pd.read_csv(P/'A_PERSISTENCE/A0_A3_VS_PERSISTENCE.csv')
print(a[['method','seed','domain','target','MAE_vs_Persistence_percent','ramp_MAE_vs_Persistence_percent']].round(2).to_string(index=False))
x=pd.read_csv(P/'B_DYNAMIC/PAIRED_DAILY_COMPARISONS.csv')
for c in ['A3 vs A0','H2 vs H1','H3-Dynamic vs H3-Static']:
    a=x[(x.contrast==c)&(x.domain=='Cold-Val')]
    print(c)
    print(a.sort_values('MAE_change_percent',ascending=False).head(3)[['seed','date','target','MAE_change_percent','ramp_MAE_change_percent']].round(2).to_string(index=False))
x=pd.read_csv(P/'B_DYNAMIC/PATH_ATTRIBUTION.csv')
print(x[(x.domain=='Cold-Val')&(x.group=='all')&(x.target=='joint')][['method','seed','Full','Shared_only','Private_only','Baseline','shared_increment_percent']].round(6).to_string(index=False))
print((P/'C_A3_COVERAGE/COVERAGE_STATUS.json').read_text())
