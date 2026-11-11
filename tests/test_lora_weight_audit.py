import json
from pathlib import Path
import struct
import tempfile
import unittest
import numpy as np
from scripts.audit_lora_study import tensors


class LoraWeightAuditTests(unittest.TestCase):
    def test_f32_trainable_tensor_bytes_are_preserved_and_nonfinite_values_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'adapter.safetensors'
            head={'head.linear2.bias':{'dtype':'F32','shape':[2],'data_offsets':[0,8]}}
            header=json.dumps(head).encode();values=np.array([.125,-2.5],dtype='<f4')
            path.write_bytes(struct.pack('<Q',len(header))+header+values.tobytes())
            np.testing.assert_array_equal(tensors(path)['head.linear2.bias'],values)
            values[0]=np.nan;path.write_bytes(struct.pack('<Q',len(header))+header+values.tobytes())
            with self.assertRaises(ValueError):tensors(path)
            head['head.linear2.bias']['data_offsets']=[0,12];header=json.dumps(head).encode()
            path.write_bytes(struct.pack('<Q',len(header))+header+np.ones(2,dtype='<f4').tobytes())
            with self.assertRaises(ValueError):tensors(path)


if __name__=='__main__':unittest.main()
