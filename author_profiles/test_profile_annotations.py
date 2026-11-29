import copy,hashlib,unittest
from profile_annotations import IDS,validate,profile,distance,merge_annotations

def row(value=0,annotator='a'):
 return dict(id='x',text_sha256=hashlib.sha256('Он сказал.'.encode()).hexdigest(),annotator=annotator,schema_version='v2-draft',features=[dict(id=k,value=value,evidence=['Он сказал.'] if value==1 else [],reason='insufficient context' if value is None else 'synthetic fixture' if value==1 else '') for k in IDS])

class Checks(unittest.TestCase):
 def test_evidence_must_be_actual_text(self):
  r=row(1);r['features'][0]['evidence']=['invented'];self.assertRaises(ValueError,validate,r,'Он сказал.')
 def test_bool_and_missing_feature_rejected(self):
  r=row();r['features'][0]['value']=True;self.assertRaises(ValueError,validate,r,'Он сказал.')
  r=row();r['features'].pop();self.assertRaises(ValueError,validate,r,'Он сказал.')
 def test_unknown_not_a_negative(self):
  p=profile([row(1),row(None),row(0)]);self.assertEqual(p[1]['frequency'],.5);self.assertEqual(p[1]['known'],2)
 def test_low_coverage_abstains(self):
  p=profile([row(None)]*10);self.assertIsNone(distance(p,p)['distance'])
 def test_disagreement_stays_unknown(self):
  m=merge_annotations(row(1,'a'),row(0,'b'));self.assertTrue(all(f['value'] is None for f in m['features']))
 def test_all_negative_is_known_zero(self):
  p=profile([row(0)]*10);q=profile([row(1)]*10);self.assertEqual(distance(p,q)['distance'],1)
 def test_valid_record_and_explicit_unknown(self):
  self.assertIsNotNone(validate(row(1),'Он сказал.'))
  r=row();del r['features'][0]['value'];self.assertRaises(ValueError,validate,r,'Он сказал.')
 def test_different_schema_cannot_merge(self):
  a=row(0,'a');b=row(0,'b');b['schema_version']='other';self.assertRaises(ValueError,merge_annotations,a,b)

if __name__=='__main__':unittest.main()
