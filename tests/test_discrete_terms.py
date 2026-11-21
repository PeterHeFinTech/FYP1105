"""Exercise categorical terms through actual worker training and decoding."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

class DiscreteTermTest(unittest.TestCase):
    def test_worker_training_preserves_observed_term_support(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / 'source'
            source.mkdir()
            schema = {'shared': ['income'], 'party_a_private': ['loan_term'],
                      'party_b_private': ['property_value']}
            (source/'report.json').write_text(json.dumps(schema))
            common = {'alignment_id': list(range(36)),
                      'income': [str(30+i) for i in range(36)],
                      'action_taken': ['1', '2', '3']*12}
            pd.DataFrame({**common, 'loan_term': ['180', '360', 'Exempt', '']*9}).to_csv(source/'party_a_train.csv', index=False)
            pd.DataFrame({**common, 'property_value': [str(100000+i*10000) for i in range(36)]}).to_csv(source/'party_b_train.csv', index=False)
            out=Path(tmp)/'run'
            result=subprocess.run([sys.executable, str(ROOT/'federated_hmda.py'),
                '--source', str(source), '--out', str(out), '--epochs', '1', '--steps', '1',
                '--rows', '48', '--seed', '7', '--categorical-loan-term'],
                capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            generated=pd.read_csv(out/'synthetic.csv', dtype=str, keep_default_na=False)
            self.assertEqual(len(generated),48)
            self.assertTrue(set(generated.loan_term) <= {'180','360','Exempt',''})
            self.assertEqual(list(generated), ['income','loan_term','property_value','action_taken'])
            self.assertTrue(set(generated.action_taken) <= {'1','2','3'})
            report=json.loads((out/'report.json').read_text())
            self.assertEqual(report['loan_term_encoding'],'categorical')
            self.assertEqual(report['seed'],7)

if __name__ == '__main__':
    unittest.main()
