import subprocess
import json
from pathlib import Path
import tempfile
import unittest

from scripts.gcloud_detached_adapter import detached_spec,replacement


class DetachedTransportTests(unittest.TestCase):
    def test_command_is_preserved_and_transport_identity_is_idempotent(self):
        command="sudo env VOC_DEADLINE_EPOCH='20000' bash '/fixed/scripts/gcp_resource_vm.sh'"
        first=detached_spec(command,10000);second=detached_spec(command,10001)
        self.assertEqual(first['unit'],second['unit']);self.assertIn(command,first['body'])
        self.assertIn('t.replace(p)',first['body'])
        subprocess.run(['bash','-n'],input=first['body'],text=True,check=True)
        self.assertEqual(replacement(['compute','ssh','vm','--command=old'],'new'),
                         ['compute','ssh','vm','--command=new'])
        self.assertEqual(replacement(['compute','ssh','vm','--command','old'],'new'),
                         ['compute','ssh','vm','--command=new'])
        with self.assertRaises(ValueError):detached_spec(command,19900)
        with tempfile.TemporaryDirectory() as temporary:
            successful=detached_spec("env VOC_DEADLINE_EPOCH='20000' true",10000)
            prefix=str(Path(temporary)/'job')
            body=successful['body'].replace(successful['prefix'],prefix)
            subprocess.run(['bash'],input=body,text=True,check=True)
            self.assertEqual(json.loads(Path(prefix+'.exit.json').read_text()),{'exit_code':0})
            self.assertFalse(Path(prefix+'.exit.temporary').exists())


if __name__=='__main__':unittest.main()
