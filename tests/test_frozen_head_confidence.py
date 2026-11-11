import unittest
import numpy as np
from scipy.special import logsumexp
from scripts.frozen_head_confidence import project,weights_block


class FrozenHeadConfidenceTests(unittest.TestCase):
    def test_streaming_statistics_match_dense_softmax_across_vocabulary_chunks(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(5,4)).astype(np.float32);w=rng.normal(size=(11,4)).astype(np.float32)
        last=np.array([0,3,6,8,10]);actual=project(x,w,2,9,last,dtype='FP32',chunk_rows=3)
        z=x@w.astype(np.float16).astype(np.float32).T;lp=z.astype(float)-logsumexp(z,axis=1)[:,None];p=np.exp(lp);top=np.sort(z,axis=1)[:,-2:]
        expected=np.c_[-(p*lp).sum(axis=1)/np.log(11),p.max(axis=1),top[:,1]-top[:,0],
            -np.log((p*p).sum(axis=1))/np.log(11),p[:,2],p[:,9],p[np.arange(5),last],(z[:,2]==z.max(axis=1)).astype(float)]
        np.testing.assert_allclose(actual,expected,rtol=2e-6,atol=2e-6)

    def test_uniform_head_and_bfloat_weight_conversion(self):
        x=np.ones((2,3),np.float32);w=np.zeros((9,3),np.float32)
        f=project(x,w,2,8,[1,7],dtype='FP32',chunk_rows=4)
        np.testing.assert_allclose(f[:,[0,3]],1.);np.testing.assert_allclose(f[:,[1,4,5,6]],1/9)
        values=np.array([[.25,-.5,2.]],np.float32);bits=(values.view(np.uint32)>>16).astype(np.uint16)
        np.testing.assert_array_equal(weights_block(bits,0,1,'BF16'),values)

    def test_noncausal_or_misaligned_input_shapes_and_ids_are_rejected(self):
        with self.assertRaises(ValueError):project(np.zeros((2,4)),np.zeros((9,3)),2,8,[1,2],dtype='FP32')
        with self.assertRaises(ValueError):project(np.zeros((2,3)),np.zeros((9,3)),2,8,[1,20],dtype='FP32')


if __name__=='__main__':unittest.main()
