import json
import tempfile
import unittest
from pathlib import Path
from scripts.validate_figure_approvals import sha, validate_online


def fixture(tmp_path):
    (tmp_path/'figure.png').write_bytes(b'fixture-image')
    (tmp_path/'figure.pdf').write_bytes(b'fixture-pdf')
    f=dict(id='figure-01',sha256=sha(tmp_path/'figure.png'),pdf_sha256=sha(tmp_path/'figure.pdf'),
        image='figure.png',pdf_source='figure.pdf',version='round-two')
    m=dict(batch='batch-two',figures=[f,dict(f,id='figure-02')])
    mp=tmp_path/'manifest.json';mp.write_text(json.dumps(m))
    r=dict(seq=1,batch=m['batch'],figure_id=f['id'],image_hash=f['sha256'],pdf_hash=f['pdf_sha256'],
        version=f['version'],decision='provisional',author_id='test-author',request_id='test-receipt',created_at='2026-11-15T22:00:00Z')
    return mp,r


def check(tmp_path,mp,rows):
    rp=tmp_path/'reviews.json';rp.write_text(json.dumps(dict(records=rows)))
    return validate_online(mp,rp,tmp_path,tmp_path,['figure-01'])


def test_explicit_temporary_approval_is_version_specific_and_partial(tmp_path):
    mp,r=fixture(tmp_path)
    assert check(tmp_path,mp,[r])['passed']
    assert not check(tmp_path,mp,[dict(r,pdf_hash='0'*64)])['passed']
    assert not check(tmp_path,mp,[dict(r,author_id='')])['passed']
    (tmp_path/'figure.png').write_bytes(b'changed-image')
    assert not check(tmp_path,mp,[r])['passed']


def test_later_revision_request_revokes_earlier_approval(tmp_path):
    mp,r=fixture(tmp_path)
    assert not check(tmp_path,mp,[r,dict(r,seq=2,decision='revise',request_id='later')])['passed']
    assert not check(tmp_path,mp,[])['passed']


class OnlineApprovalTests(unittest.TestCase):
    def test_temporary_and_version_binding(self):
        with tempfile.TemporaryDirectory() as directory:
            test_explicit_temporary_approval_is_version_specific_and_partial(Path(directory))

    def test_revocation(self):
        with tempfile.TemporaryDirectory() as directory:
            test_later_revision_request_revokes_earlier_approval(Path(directory))


if __name__=='__main__':unittest.main()
