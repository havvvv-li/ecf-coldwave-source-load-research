import unittest
import numpy as np
import pandas as pd
from ecf import Threshold, daily_temperature, fit_t05, compute_ecf

class ECFTests(unittest.TestCase):
    def setUp(self):
        self.axis=pd.date_range('2024-01-01',periods=100,freq='D',tz='Asia/Shanghai')
        self.s=pd.Series(10.,index=self.axis)
        self.p=pd.Series(['Train']*60+['Validation']*20+['Test']*20,index=self.axis)
        self.t=Threshold(0.,'Train','2024-01-01','2024-02-29',60)
    def calc(self): return compute_ecf(self.s,self.p,self.t)
    def test_three_day_not_single(self):
        self.s.iloc[40:43]=[-10,20,20]
        self.assertEqual(self.calc().iloc[40].label,'NON_COLD')
    def test_exact_formula(self):
        self.s.iloc[40:43]=-5
        r=self.calc().iloc[40]
        self.assertEqual(r.eci_sig,-5);self.assertEqual(r.eci_accl,-15);self.assertEqual(r.ecf,-75)
    def test_target_day_not_seven_days_earlier(self):
        self.s.iloc[50:53]=-5
        self.assertEqual(self.calc().iloc[50].label,'COLD');self.assertEqual(self.calc().iloc[43].label,'NON_COLD')
    def test_equal_threshold_non_cold(self):
        self.s.iloc[40:43]=0
        self.assertEqual(self.calc().iloc[40].label,'NON_COLD')
    def test_past_30_includes_d_minus_30_excludes_d(self):
        self.s.iloc[10]=40;self.s.iloc[40:43]=-5
        self.assertEqual(self.calc().iloc[40].eci_accl,-16)
    def test_first_30(self):
        self.assertTrue((self.calc().iloc[:30].label=='UNDETERMINED').all())
        self.assertEqual(self.calc().iloc[30].label,'NON_COLD')
    def test_boundary_last_two(self):
        r=self.calc()
        for i in [58,59,78,79]:self.assertEqual(r.iloc[i].reason,'FORWARD_PARTITION_BOUNDARY')
    def test_later_partition_can_use_past(self):
        for i in [60,80]:self.assertEqual(self.calc().iloc[i].label,'NON_COLD')
    def test_test_last_two(self):
        self.assertTrue((self.calc().iloc[-2:].label=='UNDETERMINED').all())
    def test_missing_history(self):
        self.s.iloc[10]=np.nan
        self.assertEqual(self.calc().iloc[40].reason,'MISSING_REQUIRED_TEMPERATURE')
    def test_missing_forward(self):
        self.s.iloc[42]=np.nan
        self.assertEqual(self.calc().iloc[40].reason,'MISSING_REQUIRED_TEMPERATURE')
    def test_threshold_references_and_linear(self):
        s=pd.Series(np.arange(100.),index=self.axis)
        a=fit_t05(s,self.axis[0],self.axis[59],'Train')
        b=fit_t05(s,self.axis[0],self.axis[79],'Dev')
        c=fit_t05(s,self.axis[0],self.axis[-1],'All')
        self.assertAlmostEqual(a.value,2.95);self.assertAlmostEqual(b.value,3.95);self.assertAlmostEqual(c.value,4.95)
    def test_no_test_refit(self):
        a=self.calc();self.s.iloc[80:]=1000
        b=self.calc();self.assertEqual(a.iloc[40].ecf,b.iloc[40].ecf);self.assertEqual(self.t.value,0)
    def test_daily_extrema_not_arithmetic(self):
        idx=pd.date_range('2024-01-01',periods=24,freq='h',tz='Asia/Shanghai')
        s=pd.Series([0]*23+[10],index=idx)
        self.assertEqual(daily_temperature(s,'1h').iloc[0],5)
    def test_partial_day_invalid(self):
        idx=pd.date_range('2024-01-01',periods=23,freq='h',tz='Asia/Shanghai')
        self.assertTrue(daily_temperature(pd.Series(0.,index=idx),'1h').isna().all())
    def test_missing_native_temperature(self):
        idx=pd.date_range('2024-01-01',periods=288,freq='5min',tz='Asia/Shanghai')
        s=pd.Series(1.,index=idx);s.iloc[3]=np.nan
        self.assertTrue(daily_temperature(s,'5min').isna().all())
    def test_timezone_conversion(self):
        idx=pd.date_range('2023-12-31 16:00',periods=24,freq='h',tz='UTC')
        self.assertEqual(daily_temperature(pd.Series(1.,index=idx),'1h').index[0],pd.Timestamp('2024-01-01',tz='Asia/Shanghai'))
    def test_duplicate_rejected(self):
        with self.assertRaises(ValueError):daily_temperature(pd.concat([self.s,self.s]),'1D')
    def test_explicit_missing_day_required(self):
        with self.assertRaises(ValueError):compute_ecf(self.s.drop(self.axis[10]),self.p.drop(self.axis[10]),self.t)
    def test_unknown_partition_rejected(self):
        self.p.iloc[30]='Unknown'
        with self.assertRaises(ValueError):self.calc()
    def test_offgrid_invalidates_whole_day(self):
        idx=pd.date_range('2024-01-01',periods=24,freq='h',tz='Asia/Shanghai')
        s=pd.Series(1.,index=idx)
        s.loc[pd.Timestamp('2024-01-01 00:03',tz='Asia/Shanghai')]=2
        self.assertTrue(daily_temperature(s.sort_index(),'1h').isna().all())
    def test_suspected_missing_code_day_invalid(self):
        idx=pd.date_range('2024-01-01',periods=24,freq='h',tz='Asia/Shanghai')
        s=pd.Series(1.,index=idx);s.iloc[3]=999999
        self.assertTrue(daily_temperature(s,'1h').isna().all())
    def test_daily_nonmidnight_rejected(self):
        self.s.index=self.s.index+pd.Timedelta(hours=1)
        self.p.index=self.s.index
        with self.assertRaises(ValueError):self.calc()

if __name__=='__main__':unittest.main(verbosity=2)
