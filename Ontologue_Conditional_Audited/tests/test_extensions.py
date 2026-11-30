import unittest
from pathlib import Path
import tempfile
import numpy as np
import torch
from conditional.model import site_mass_loss
from conditional.frontier import FrontierDecoder, reverse_rank
from ontologue.io import Ontology

class Extensions(unittest.TestCase):
    def test_site_unknown_mask(self):
        a=torch.tensor([[[.1,.9],[.5,.5]]],requires_grad=True); s=torch.tensor([[[0.,1.],[0.,0.]]]); p=torch.tensor([[True,True]])
        loss,n=site_mass_loss(a,s,p); self.assertEqual(n,1); loss.backward(); self.assertEqual(float(a.grad[0,1].sum()),0)
    def test_frontier(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'go.obo';p.write_text('[Term]\nid: GO:0000001\nnamespace: molecular_function\n[Term]\nid: GO:0000002\nnamespace: molecular_function\nis_a: GO:0000001\n[Term]\nid: GO:0000003\nnamespace: molecular_function\nis_a: GO:0000001\n'); terms=['GO:0000001','GO:0000002','GO:0000003']; f=FrontierDecoder(Ontology(p),terms)
            self.assertEqual(f.frontier(terms),set(terms[1:])); a=np.array([[.1,.8,.7],[.2,.1,.9]]);f.fit(a,[terms,terms[2:]]); self.assertEqual(len(f.decode(a)),2);self.assertEqual(reverse_rank(a,terms,['x','y'],[terms[1]])[0][0],'x')
