"""Tests for label masking and evaluation."""
import unittest
import numpy as np
import torch
from train_profile_student import masked_bce, metrics


class SupervisionContracts(unittest.TestCase):
    def test_unknown_labels_have_zero_gradient(self):
        logits=torch.tensor([[.2,7.0],[-.3,-4.0]],requires_grad=True)
        target=torch.tensor([[1.,float('nan')],[0.,float('nan')]])
        loss=masked_bce(logits,target)
        expected=torch.nn.functional.binary_cross_entropy_with_logits(logits[:,0],target[:,0])
        self.assertAlmostEqual(loss.item(),expected.item(),places=7)
        loss.backward()
        self.assertTrue(torch.equal(logits.grad[:,1],torch.zeros(2)))

    def test_unknown_labels_do_not_change_metrics(self):
        target=np.full((3,8),np.nan)
        target[:,0]=[0,1,1]
        scores=np.zeros((3,8));scores[:,0]=[.1,.9,.8]
        first=metrics(target,scores)
        scores[:,1:]=1
        second=metrics(target,scores)
        self.assertEqual(first,second)
        self.assertEqual(first['macro_f1_eligible'],1)
        self.assertEqual(first['eligible_features'],1)

    def test_all_negative_feature_is_not_claimed_validated(self):
        target=np.zeros((3,8));scores=np.zeros_like(target)
        result=metrics(target,scores)
        self.assertEqual(result['eligible_features'],0)
        self.assertIsNone(result['macro_f1_eligible'])


if __name__=='__main__':
    unittest.main()
