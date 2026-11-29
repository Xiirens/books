import unittest
from evaluate_author_profiles import retrieval

class EvaluationTests(unittest.TestCase):
 def setUp(self):
  self.books=[dict(book_id=str(i),author=str(i)) for i in range(3)]
 def test_unique_correct_and_permutations(self):
  r=retrieval([[0,1,1],[1,0,1],[1,1,0]],self.books,self.books)
  self.assertEqual(r['accuracy'],1);self.assertEqual(r['exact_permutation_tail_fraction'],1/6)
 def test_tie_is_not_a_success(self):
  r=retrieval([[0,0,0]]*3,self.books,self.books)
  self.assertEqual(r['accuracy'],0);self.assertTrue(all(q['status']=='tie' for q in r['queries']))
 def test_missing_comparison_abstains(self):
  r=retrieval([[None,1,1],[1,0,1],[1,1,0]],self.books,self.books)
  self.assertEqual(r['answered'],2);self.assertEqual(r['total'],3);self.assertNotIn('exact_permutation_tail_fraction',r)
 def test_no_unique_matching_constraint(self):
  r=retrieval([[0,1,1]]*3,self.books,self.books)
  self.assertEqual(r['correct'],1)

if __name__=='__main__':unittest.main()
