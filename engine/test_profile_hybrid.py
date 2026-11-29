import unittest
import numpy as np
from profile_hybrid import Hybrid,FEATURES

class RoutingTests(unittest.TestCase):
    def test_each_feature_uses_its_own_selected_component(self):
        class Fake:
            def predict(self,name,texts):
                offset={'a':0.1,'b':0.5}[name]
                return np.tile(np.arange(8)*.01+offset,(len(texts),1))
        model=Hybrid.__new__(Hybrid);model.components=Fake()
        model.routes={k:('a' if j%2==0 else 'b') for j,k in enumerate(FEATURES)}
        p=model.predict(['Первый текст','Второй текст'])
        expected=np.array([j*.01+(.1 if j%2==0 else .5) for j in range(8)])
        np.testing.assert_allclose(p,np.tile(expected,(2,1)))
    def test_empty_input_rejected(self):
        model=Hybrid.__new__(Hybrid)
        with self.assertRaises(ValueError):model.predict([' '])

if __name__=='__main__':unittest.main()
