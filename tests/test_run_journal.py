import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'segagent/evaltools'))
from run_journal import RunJournal, sample_hash


def sample(i):
    return {'img_path': f'image-{i}', 'height': 2, 'width': 2, 'caption':[f'caption-{i}'], 'gt_mask': {'counts':'abc','size':[2,2]}}

def pred(i): return {'caption':[f'caption-{i}'], 'pred_list':[{'mask':{'size':[2,2],'counts':'abc'}}]}

class JournalTests(unittest.TestCase):
    def test_interrupted_run_resumes_without_reprocessing_and_matches_full(self):
        with tempfile.TemporaryDirectory() as d:
            identity={'config':'same','expected_count':5}
            first=RunJournal(d,identity)
            for i in range(2): first.commit(i,sample_hash(sample(i)),pred(i))
            first.close()
            resumed=RunJournal(d,identity,resume=True)
            results=[]; newly_computed=[]
            for i in range(5):
                sh=sample_hash(sample(i)); r=resumed.load(i,sh)
                if r is None:
                    newly_computed.append(i);r=pred(i);resumed.commit(i,sh,r)
                results.append(r)
            resumed.close()
            self.assertEqual(newly_computed,[2,3,4])
            self.assertEqual(results,[pred(i) for i in range(5)])
            self.assertEqual(len(list((Path(d)/'records').glob('*.json'))),5)

    def test_rejects_changed_config_corrupted_sample_and_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            j=RunJournal(d,{'identity':'one'});j.commit(0,sample_hash(sample(0)),pred(0))
            with self.assertRaises(RuntimeError):j.commit(0,sample_hash(sample(0)),pred(0))
            j.close()
            with self.assertRaisesRegex(RuntimeError,'configuration'):RunJournal(d,{'identity':'other'},resume=True)
            j=RunJournal(d,{'identity':'one'},resume=True)
            with self.assertRaisesRegex(RuntimeError,'identity mismatch'):j.load(0,sample_hash(sample(1)))
            p=Path(d)/'records/00000000.json';x=json.loads(p.read_text());x['record']['caption']=['tampered'];p.write_text(json.dumps(x))
            with self.assertRaisesRegex(RuntimeError,'checksum mismatch'):j.load(0,sample_hash(sample(0)))
            j.close()

    def test_requires_explicit_resume_and_disallows_two_writers(self):
        with tempfile.TemporaryDirectory() as d:
            j=RunJournal(d,{'identity':'one'})
            with self.assertRaisesRegex(RuntimeError,'Another process'):RunJournal(d,{'identity':'one'},resume=True)
            j.close()
            with self.assertRaisesRegex(RuntimeError,'use --resume'):RunJournal(d,{'identity':'one'})
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(RuntimeError,'manifest not found'):RunJournal(d,{'identity':'one'},resume=True)

if __name__ == '__main__':unittest.main()
