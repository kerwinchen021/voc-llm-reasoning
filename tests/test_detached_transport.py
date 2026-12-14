import subprocess
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import contextlib
import io
from types import SimpleNamespace

from scripts.gcloud_detached_adapter import detached_spec,replacement,prepare_python,is_detached_study


class DetachedTransportTests(unittest.TestCase):
    def test_frozen_evaluation_is_detached_but_health_queries_are_direct(self):
        self.assertTrue(is_detached_study("sudo env VOC_DEADLINE_EPOCH='20000' bash /fixed/scripts/gcp_resume_batch_vm.sh"))
        self.assertTrue(is_detached_study("sudo env VOC_DEADLINE_EPOCH=20000 bash /fixed/scripts/gcp_tail_stage_vm.sh"))
        self.assertFalse(is_detached_study('sudo cat outputs/current_phase.json'))
        self.assertFalse(is_detached_study(None))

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

    def test_completed_or_unloaded_jobs_are_never_replayed(self):
        with tempfile.TemporaryDirectory() as temporary:
            spec=detached_spec("env VOC_DEADLINE_EPOCH='20000' true",10000)
            original=spec['prefix'];spec['prefix']=str(Path(temporary)/'job')
            spec['body']=spec['body'].replace(original,spec['prefix'])
            code=prepare_python(spec);starts=[]
            def fake_run(args,**kwargs):
                if args[0]=='systemctl':return SimpleNamespace(stdout='not-found\n',returncode=1)
                starts.append(args);return SimpleNamespace(returncode=0)
            with patch('subprocess.run',side_effect=fake_run),contextlib.redirect_stdout(io.StringIO()):
                exec(compile(code,'unit-test-detached','exec'),{})
                self.assertEqual(len(starts),1)
                self.assertTrue(any(a.startswith('--property=User=') for a in starts[0]))
                self.assertTrue(any(a.startswith('--property=WorkingDirectory=') for a in starts[0]))
                with self.assertRaisesRegex(AssertionError,'refuse automatic replay'):
                    exec(compile(code,'unit-test-detached','exec'),{})
                Path(spec['prefix']+'.exit.json').write_text('{"exit_code":0}')
                exec(compile(code,'unit-test-detached','exec'),{})
                self.assertEqual(len(starts),1)


if __name__=='__main__':unittest.main()
