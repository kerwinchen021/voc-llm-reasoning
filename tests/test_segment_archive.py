import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

from scripts.import_segment_archive import import_archive


class SegmentArchiveTests(unittest.TestCase):
    def test_choice_stage_keeps_outcomes_opaque_and_full_stage_cannot_change_sealed_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);archive=root/'source.tar.gz';prefix='outputs/resource-study-001'
            files={'0p6b-pilot8/manifest.json':b'{"status":"complete"}',
                   '0p6b-pilot8/states.jsonl':b'{"state":"causal"}\n',
                   '0p6b-pilot8/batches.jsonl':b'UNPARSED-OUTCOME-SENTINEL\n'}
            with tarfile.open(archive,'w:gz') as out:
                for name,payload in files.items():
                    m=tarfile.TarInfo(prefix+'/'+name);m.size=len(payload);out.addfile(m,io.BytesIO(payload))
            destination=root/'saved';report=import_archive(archive,destination,prefix,'choices')
            self.assertFalse(report['outcome_files_opened'])
            self.assertFalse((destination/'0p6b-pilot8/batches.jsonl').exists())
            import_archive(archive,destination,prefix,'full')
            self.assertEqual((destination/'0p6b-pilot8/batches.jsonl').read_bytes(),files['0p6b-pilot8/batches.jsonl'])
            (destination/'0p6b-pilot8/states.jsonl').write_bytes(b'CHANGED')
            with self.assertRaisesRegex(ValueError,'Existing frozen bytes differ'):
                import_archive(archive,destination,prefix,'full')


if __name__=='__main__':unittest.main()
