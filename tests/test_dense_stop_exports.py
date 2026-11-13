from pathlib import Path
import io,json,tarfile,tempfile,unittest
from scripts.audit_compare_study import digest
from scripts.analyze_dense_stop import index_groups
from scripts.dense_stop_design import configurations
from scripts.import_dense_stop_archive import import_archive


class ExportTests(unittest.TestCase):
    def test_every_strong_control_is_retained_in_the_baseline_frontier(self):
        cells=configurations();points=[{'configuration_id':c['configuration_id']} for c in cells]
        groups,ours,bases=index_groups(points)
        self.assertEqual(len(ours),20);self.assertEqual(len(bases),15)
        self.assertEqual(set(ours)|set(bases),set(range(35)))
        self.assertFalse(set(ours)&set(bases))
        for i,c in enumerate(cells):
            if c['family'] in ('confidence','accuracy_control','mean_control','previous','fixed'):
                self.assertIn(i,bases)
        self.assertEqual(len(groups['Token VoC']),10);self.assertEqual(len(groups['Joint VoC']),10)

    def fixture(self,root,name):
        private=root/'private';private.mkdir();archive=private/'results.tar.gz'
        with tarfile.open(archive,'w:gz') as t:
            data=b'private outcome\n';m=tarfile.TarInfo(name);m.size=len(data);t.addfile(m,io.BytesIO(data))
        (private/'completed.json').write_text(json.dumps(dict(raw_answers_not_inspected=True,archive_sha256=digest(archive),source_commit='abc')))
        return private,root/'public'

    def test_seal_does_not_open_test_batches(self):
        with tempfile.TemporaryDirectory() as d:
            private,public=self.fixture(Path(d),'outputs/dense-stop/test/cell/batches.jsonl')
            proof=import_archive(private,public,'seal')
            self.assertFalse(proof['test_outcomes_opened']);self.assertEqual(proof['imported_raw_sha256'],{})
            self.assertFalse((public/'run/test/cell/batches.jsonl').exists())

    def test_unblinding_requires_a_completed_first_stage(self):
        with tempfile.TemporaryDirectory() as d:
            private,public=self.fixture(Path(d),'outputs/dense-stop/test/cell/batches.jsonl')
            with self.assertRaisesRegex(ValueError,'Import the seal'):
                import_archive(private,public,'full','pretend-commit')

    def test_import_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as d:
            private,public=self.fixture(Path(d),'outputs/dense-stop/../escape.txt')
            with self.assertRaisesRegex(ValueError,'Unsafe archive'):
                import_archive(private,public,'seal')
            self.assertFalse((Path(d)/'escape.txt').exists())


if __name__=='__main__':unittest.main()
