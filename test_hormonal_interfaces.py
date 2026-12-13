import json
from pathlib import Path
import tempfile
import unittest
from importlib.util import find_spec

from hormonal_body import EnergyPools, transfer
from hormones import HormoneState, load_profile


class HormoneTest(unittest.TestCase):
    def test_flux_needs_receptor_and_conserves_resource(self):
        for insulin, glucagon, targets, expected in [(1,0,(True,True),(6,9)),(1,0,(False,True),(10,5)),
                                                     (0,1,(True,True),(13,2)),(1,1,(True,True),(9,6))]:
            pools = EnergyPools(10,5)
            transfer(pools, insulin, glucagon, *targets)
            self.assertEqual((pools.available,pools.buffer), expected)

    @unittest.skipUnless(find_spec("torch"), "needs the Qwen dependencies")
    def test_snapshot_applied_to_delta_once_and_only_in_target_rows(self):
        import torch
        from qwen_online import Event, WeightOwner, propose
        from plastic_growth import PlasticEdges
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"profile.json"
            profile=dict(receptors=[dict(hormone="h055",rows=[0],strengthen=-.5,weaken=1)],
                         levels=[{"h055":1},{}])
            p.write_text(json.dumps(profile))
            first, neutral=load_profile(p,2,2)
            profile["receptors"][0]["hormone"]="h033"
            p.write_text(json.dumps(profile))
            with self.assertRaises(ValueError):
                load_profile(p,2,2)
        owner=WeightOwner(torch.full((2,2),.2))
        e=Event(1,0,(0,1),(0,1),first)
        proposal=propose(e,owner.eligible)
        owner.commit(proposal)
        owner.commit(proposal)
        torch.testing.assert_close(owner.block,torch.tensor([[.205,.205],[.21,.21]]))
        owner.commit(propose(Event(2,1,(0,),(),first),owner.eligible))
        self.assertAlmostEqual(owner.block[0,0].item(),.205*.99,places=6)
        owner.commit(propose(Event(3,2,(0,),(0,),neutral),owner.eligible))
        self.assertAlmostEqual(owner.block[0,0].item(),.205*.99+.05*(.4-.205*.99),places=6)
        with torch.no_grad():
            layer=torch.nn.Linear(2,2,bias=False)
            edge=PlasticEdges(layer,[(0,0,1),(1,1,-1)],False)
            edge.commit(layer,torch.tensor([1.,-1.]),torch.ones(2),.1,.1,first)
            torch.testing.assert_close(edge.values,torch.tensor([.0005,-.001]))
