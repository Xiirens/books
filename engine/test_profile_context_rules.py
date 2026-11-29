import unittest
from profile_context_rules import profile,FEATURES

class ScopeTests(unittest.TestCase):
    def value(self,text,key):return profile(text)['labels'][FEATURES.index(key)]
    def test_negation_scope(self):
        self.assertEqual(self.value('Он не решил уезжать.',39),0)
        self.assertEqual(self.value('Он решил не уезжать.',39),1)
        self.assertEqual(self.value('Он не приказал уходить.',40),0)
        self.assertEqual(self.value('Он приказал не уходить.',40),1)
    def test_another_event_can_be_present(self):
        self.assertEqual(self.value('Она не решила, но он уже выбрал другой путь.',39),1)
    def test_spatial_mention_survives_negation(self):
        self.assertEqual(self.value('В комнате не было двери.',5),1)
    def test_non_action_and_permission(self):
        self.assertEqual(self.value('Студент решил уравнение.',39),0)
        self.assertEqual(self.value('Учителю разрешили уйти.',40),0)
        self.assertEqual(self.value('Учителю не разрешили уйти.',40),1)
    def test_quotes_are_exact(self):
        text='Он решил не уезжать. В комнате не было двери.'
        r=profile(text)
        for group in [r['evidence'],r['excluded']]:
            for cues in group.values():
                for cue in cues:self.assertEqual(text[cue['start']:cue['end']],cue['text'])

if __name__=='__main__':unittest.main()
