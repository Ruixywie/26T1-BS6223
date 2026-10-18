"""CPU engineering checks; synthetic grids are not research evaluation data."""
import sys
import unittest
from pathlib import Path
import torch
from mri_shared.models import JointModel, patchify, unpatchify
from mri_shared.exchange import MatchedExchange, Relation, valid_support

torch.set_num_threads(2)

class Models(unittest.TestCase):
    def test_original_definition_equivalence(self):
        root=Path(__file__).resolve().parents[1]/'research'
        sys.path.insert(0,str(root/'joint_working_v1'))
        import joint_model
        from unified_model import UnifiedModel
        torch.manual_seed(101)
        original=joint_model.JointModel(UnifiedModel()).eval()
        torch.manual_seed(101)
        packaged=JointModel().eval()
        self.assertEqual(sum(p.numel() for p in packaged.parameters()),6626541)
        self.assertEqual(list(original.state_dict()),list(packaged.state_dict()))
        for name,value in original.state_dict().items():
            self.assertTrue(torch.equal(value,packaged.state_dict()[name]),name)
        # A legal smaller grid only for CPU code-equivalence verification.
        x=torch.randn(1,24,20,20,20)
        with torch.inference_mode():
            for task,shape in [('seg',(1,5,80,80,80)),('gen',(1,8,20,20,20))]:
                a=original(x,task);b=packaged(x,task)
                self.assertEqual(tuple(b.shape),shape)
                self.assertTrue(torch.equal(a,b),task)

    def test_patch_roundtrip(self):
        x=torch.randn(2,8,10,6,4)
        self.assertTrue(torch.equal(x,unpatchify(patchify(x,2),2,8,(5,3,2))))

    def test_affinity_validity(self):
        x=torch.randn(1,32,5,6,4)
        a=Relation()(x)
        self.assertTrue(torch.isfinite(a).all())
        self.assertTrue(torch.allclose(a.sum(1),torch.ones_like(a[:,0]),atol=1e-6))
        self.assertEqual(int(torch.count_nonzero(a[~valid_support(x)])),0)

    def test_relation_transfer_retains_receiver_values(self):
        m=MatchedExchange().eval()
        self.assertEqual(sum(p.numel() for p in m.parameters()),5474)
        # Nonzero writeback makes the isolation test sensitive to changed values.
        torch.nn.init.normal_(m.recipient['seg'].write.weight,std=.1)
        s=torch.randn(1,32,5,5,5);g=torch.randn_like(s)
        with torch.inference_mode():
            a=m(s,g,arm='relation')[0]
            feature_before=m(s,g,arm='feature')[0]
            m.recipient['gen'].value.weight.add_(10)
            m.recipient['gen'].value.bias.add_(10)
            b=m(s,g,arm='relation')[0]
            feature_after=m(s,g,arm='feature')[0]
        self.assertTrue(torch.equal(a,b))
        self.assertFalse(torch.allclose(feature_before,feature_after))

if __name__=='__main__':unittest.main()
