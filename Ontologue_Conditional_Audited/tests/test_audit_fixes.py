import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import scipy.sparse as sp

from evolution.alignment import AlignmentSearch, CODE, FIELDS, Hit, map_btop
from evolution.profiles import Profiles
from evolution.transfer import refine


class TracebackTest(unittest.TestCase):
    def test_actual_export_contract(self):
        self.assertEqual(FIELDS[-1], 'btop')
        self.assertNotIn('qseq', FIELDS)
        self.assertNotIn('sseq', FIELDS)

    def test_insertions_and_deletions(self):
        _,hit=map_btop(['q','r','60','40','1','4','1','4','1C--C2'],{'q':'ACDE'},{'r':'ACDE'})
        self.assertEqual(hit.residues.tolist(),[CODE['A'],-1,CODE['D'],CODE['E']])

    def test_offsets_and_substitution(self):
        _,hit=map_btop(['q','r','66.7','40','2','4','2','4','1CD1'],{'q':'MACEM'},{'r':'MADEM'})
        self.assertEqual(hit.residues.tolist(),[-1,CODE['A'],CODE['D'],CODE['E'],-1])

    def test_ambiguous_residues_masked(self):
        _,hit=map_btop(['q','r','100','40','1','2','1','2','2'],{'q':'AU'},{'r':'AX'})
        self.assertEqual(hit.residues.tolist(),[CODE['A'],-1])

    def test_corrupt_and_invalid_tracebacks(self):
        for btop in ('3','1--1','1A!','1CD','1C-'):
            with self.subTest(btop=btop),self.assertRaises(ValueError):
                map_btop(['q','r','50','40','1','2','1','2',btop],{'q':'AC'},{'r':'AC'})

    def test_file_to_profile_to_sparse_prediction(self):
        x='A'*16
        refs={str(i):('A' if i<4 else 'C')*16 for i in range(8)}
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'hits.tsv'
            p.write_text(''.join(f'q\t{k}\t{100 if int(k)<4 else 0}\t40\t1\t16\t1\t16\t'+('16' if int(k)<4 else 'AC'*16)+'\n' for k in refs))
            hits=AlignmentSearch.read(p,{'q':x},refs)['q']
        # The identity values differ by design, so a matched profile must abstain.
        labels={k:({'P','T'} if int(k)<4 else {'P'}) for k in refs}
        profile=Profiles(hits,x,labels,{k:k for k in refs},17,'q')
        self.assertEqual(profile.measure('T',{'P'},'matched').reliability,0.)
        e=profile.measure('T',{'P'},'unmatched')
        self.assertGreater(e.value,0.)
        self.assertGreater(len(e.top_positions),0)
        sharp=sp.csr_matrix([[.5]],dtype=np.float32)
        self.assertGreater(refine(sharp,[e.value],[e.reliability],np.array([0]),[1],.69)[0,0],.5)

    def test_truncated_traceback_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'hits.tsv'; p.write_text('q\tr\t100\t40\t1\t2\t1\t2\t2')
            with self.assertRaises(ValueError): AlignmentSearch.read(p,{'q':'AC'},{'r':'AC'})


class EvidenceSupportTest(unittest.TestCase):
    def test_position_level_support_abstains(self):
        hits=[]; labels={}; groups={}
        for i in range(4):
            k=str(i); aa=CODE['A' if i<2 else 'C']; r=np.full(16,-1,np.int8)
            r[(i%2)*8:(i%2+1)*8]=aa
            hits.append(Hit(k,40.,30.,.5,.5,r)); labels[k]={'P','T'} if i<2 else {'P'}; groups[k]=k
        p=Profiles(hits,'A'*16,labels,groups,17,'q')
        self.assertEqual(p.measure('T',{'P'},'matched').reliability,0.)

    def test_cluster_shared_between_groups_not_independent(self):
        hits=[]; labels={}; groups={}
        for i in range(4):
            k=str(i); hits.append(Hit(k,40.,30.,1.,1.,np.full(16,CODE['A' if i<2 else 'C'],np.int8)))
            labels[k]={'P','T'} if i<2 else {'P'}; groups[k]=str(i%2)
        p=Profiles(hits,'A'*16,labels,groups,17,'q')
        self.assertEqual(p.measure('T',{'P'},'matched').reliability,0.)

    def test_unsorted_sparse_rejected(self):
        s=sp.csr_matrix((np.array([.7,.5],np.float32),np.array([1,0]),np.array([0,2])),shape=(1,2))
        self.assertFalse(s.has_canonical_format)
        with self.assertRaises(ValueError): refine(s,[1,-1],[1,1],np.array([0,0]),[1],.69)

    def test_residue_contribution_reconstructs_small_profile(self):
        hits=[]; labels={}; groups={}
        for i in range(8):
            k=str(i); hits.append(Hit(k,40.,30.,1.,1.,np.full(8,CODE['A' if i<4 else 'C'],np.int8)))
            labels[k]={'P','T'} if i<4 else {'P'}; groups[k]=k
        p=Profiles(hits,'A'*8,labels,groups,17,'q'); e=p.measure('T',{'P'},'matched')
        self.assertAlmostEqual(sum(v for _,v in e.top_positions),e.value)
        self.assertEqual(len(e.top_positions),8)
