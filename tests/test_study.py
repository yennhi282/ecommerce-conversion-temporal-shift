import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from study import *
class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df=audit_data(Path(__file__).resolve().parents[1]/"data"/"online_shoppers_intention.csv")
    def test_data(self):
        self.assertEqual(self.df.shape,(12330,18));self.assertEqual(self.df.Revenue.sum(),1908)
        self.assertEqual(int(self.df.duplicated().sum()),125)
    def test_splits(self):
        a,b,c=split_data(self.df)
        self.assertEqual((len(a),len(b),len(c)),(6175,881,5274))
        self.assertFalse(set(a)&set(b));self.assertFalse(set(a)&set(c));self.assertFalse(set(b)&set(c))
    def test_feature_definitions(self):
        for f in FEATURES.values():
            self.assertNotIn("Revenue",f);self.assertNotIn("Month",f)
        self.assertTrue(set(RATE).isdisjoint(FEATURES["behavior_context"]))
        self.assertNotIn("PageValues",FEATURES["no_pagevalue"])
    def test_top_k(self):
        a=top_k(np.array([1,0,1,0]),np.array([.9,.2,.8,.1]),.5)
        self.assertEqual(a["precision"],1);self.assertEqual(a["capture"],1)
    def test_calibration(self):
        sc=calibration(np.array([0,1,1,0]),np.array([0.,1.,.95,.05]));self.assertEqual(sum(r["n"] for r in sc),4)
    def test_threshold(self):
        self.assertAlmostEqual(threshold_f1(np.array([0,0,1,1]),np.array([.1,.2,.7,.8])),.7)
    def test_unknown_category(self):
        cols=FEATURES["behavior_context"];tr,_,te=split_data(self.df)
        p=model_factory("Logistic regression",cols);p.fit(self.df.iloc[tr][cols],self.df.iloc[tr].Revenue.astype(int))
        x=self.df.iloc[te[:4]][cols].copy();x["Browser"]=999
        self.assertTrue(np.isfinite(p.predict_proba(x)).all())
if __name__=="__main__":unittest.main()
