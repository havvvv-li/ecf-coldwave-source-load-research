import unittest
import numpy as np
import pandas as pd
from dual import Threshold,daily_temperature,hourly_chifeng,compute_dual,fit_references,ensure_use,validate_temperature_source,crop_with_context

class DualTests(unittest.TestCase):
    def setUp(self):
        self.idx=pd.date_range('2024-01-01',periods=100,freq='D',tz='Asia/Shanghai')
        self.s=pd.Series(10.,index=self.idx)
        self.p=pd.Series(['Train']*60+['Validation']*20+['Test']*20,index=self.idx)
        self.t=Threshold(0.,'Train','2024-01-01','2024-02-29',60)
    def calc(self):return compute_dual(self.s,self.p,self.t)
    def test_missing_history_does_not_delete_cold_label(self):
        self.s.iloc[10]=np.nan;self.s.iloc[40:43]=-5
        r=self.calc().iloc[40]
        self.assertTrue(r.label_valid);self.assertEqual(r.cold_label,'COLD');self.assertFalse(r.ecf_value_valid)
        self.assertTrue(np.isnan(r.ECF_continuous));self.assertTrue(np.isnan(r.ECI_accl))
    def test_initial_day_label_without_30_days(self):
        self.s.iloc[:3]=-5;r=self.calc().iloc[0]
        self.assertEqual(r.cold_label,'COLD');self.assertTrue(r.label_valid);self.assertFalse(r.ecf_value_valid)
    def test_full_33_days_and_formula(self):
        self.s.iloc[40:43]=-5;r=self.calc().iloc[40]
        self.assertTrue(r.label_valid and r.ecf_value_valid);self.assertEqual(r.ECF_continuous,-75)
    def test_sign_equivalence_all_finite_values(self):
        self.s.iloc[:]=np.random.default_rng(19).normal(0,10,100)
        r=self.calc();r=r[r.ecf_value_valid]
        self.assertTrue(((r.ECF_continuous<0)==r.cold_label.eq('COLD')).all())
    def test_equal_threshold_non_cold(self):
        self.s.iloc[40:43]=0;r=self.calc().iloc[40]
        self.assertEqual(r.cold_label,'NONCOLD');self.assertEqual(r.ECF_continuous,0)
    def test_missing_future_label_invalid(self):
        self.s.iloc[42]=np.nan;r=self.calc().iloc[40]
        self.assertFalse(r.label_valid);self.assertFalse(r.ecf_value_valid)
    def test_forward_partition_protection(self):
        r=self.calc()
        for i in [58,59,78,79]:self.assertEqual(r.iloc[i].label_invalid_reason,'FORWARD_PARTITION_BOUNDARY')
    def test_past_crosses_partition_legally(self):
        r=self.calc()
        for i in [60,80]:self.assertTrue(r.iloc[i].ecf_value_valid)
    def test_last_two_test_days_invalid(self):
        self.assertTrue((~self.calc().iloc[-2:].label_valid).all())
    def test_history_only_not_reference_or_target(self):
        self.p.iloc[:30]='History';r=compute_dual(self.s,self.p,self.t,self.idx[30],self.idx[-1])
        self.assertEqual(len(r),70);self.assertTrue(r.iloc[0].ecf_value_valid)
    def test_train_threshold_excludes_validation_test(self):
        splits={'Train':('2024-01-01','2024-02-29'),'Validation':('2024-03-01','2024-03-20'),'Test':('2024-03-21','2024-04-09')}
        a=fit_references(self.s,splits);self.s.iloc[60:]=-1000;b=fit_references(self.s,splits)
        self.assertEqual(a['Train'],b['Train']);self.assertNotEqual(a['Dev'].value,b['Dev'].value)
    def test_dev_threshold_excludes_test(self):
        splits={'Train':('2024-01-01','2024-02-29'),'Validation':('2024-03-01','2024-03-20'),'Test':('2024-03-21','2024-04-09')}
        a=fit_references(self.s,splits);self.s.iloc[80:]=-1000;b=fit_references(self.s,splits)
        self.assertEqual(a['Dev'],b['Dev']);self.assertNotEqual(a['All'].value,b['All'].value)
    def test_all_only_retrospective(self):
        t=Threshold(0,'All','','',1);ensure_use(t,'retrospective')
        for purpose in ['training','generation','main','sensitivity']:
            with self.assertRaises(ValueError):ensure_use(t,purpose)
    def test_dev_not_training(self):
        with self.assertRaises(ValueError):ensure_use(Threshold(0,'Dev','','',1),'training')
    def test_liaoyang_288_and_code(self):
        idx=pd.date_range('2024-01-01',periods=288,freq='5min',tz='Asia/Shanghai')
        s=pd.Series(1.,index=idx);self.assertEqual(daily_temperature(s,'5min').iloc[0],1)
        s.iloc[7]=999999;self.assertTrue(daily_temperature(s,'5min').isna().all())
    def test_chifeng_repetition_deduplicated(self):
        idx=pd.date_range('2022-01-01',periods=96,freq='15min',tz='Asia/Shanghai')
        s=pd.Series(np.repeat(np.arange(24.),4),index=idx);h=hourly_chifeng(s)
        self.assertEqual(len(h),24);self.assertEqual(h.sum(),sum(range(24)))
        self.assertEqual(daily_temperature(h,'1h').iloc[0],11.5)
    def test_chifeng_incomplete_hour_invalid(self):
        idx=pd.date_range('2022-01-01',periods=4,freq='15min',tz='Asia/Shanghai')
        self.assertTrue(hourly_chifeng(pd.Series([1.,1.,np.nan,1.],index=idx)).isna().all())
    def test_lb_plus1_forbidden(self):
        with self.assertRaises(ValueError):validate_temperature_source('era5_response_aligned_plus1.csv','L-B','x','x')
    def test_lb_unshifted_hash_identity(self):
        validate_temperature_source('liaoning_era5_oracle_hourly_2024.csv','L-B','x','x')
        with self.assertRaises(ValueError):validate_temperature_source('liaoning_era5_oracle_hourly_2024.csv','L-B','x','y')
    def test_empty_reference_invalid(self):
        from dual import fit_t05
        with self.assertRaises(ValueError):fit_t05(self.s*float('nan'),'2024-01-01','2024-02-29','Train')
    def test_timezone_aware_context_crop(self):
        r=crop_with_context(self.s,'2024-02-15','2024-03-01')
        self.assertEqual(r.index.min(),pd.Timestamp('2024-01-16',tz='Asia/Shanghai'))
        self.assertEqual(r.index.max(),pd.Timestamp('2024-03-01',tz='Asia/Shanghai'))

if __name__=='__main__':unittest.main(verbosity=2)
