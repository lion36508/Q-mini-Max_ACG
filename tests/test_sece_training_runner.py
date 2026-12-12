import contextlib
import io
import tempfile
import unittest
from pathlib import Path
import sys
try:
    import torch
except ImportError:
    raise unittest.SkipTest("PyTorch optional dependency is not installed")
from scripts import train_sece_byte

class SECEStage1TrainingRunnerTests(unittest.TestCase):
    def run_cli(self,argv):
        previous=sys.argv
        try:
            sys.argv=["train_sece_byte.py",*argv]
            with contextlib.redirect_stdout(io.StringIO()):
                train_sece_byte.main()
        finally:
            sys.argv=previous
    def test_cpu_training_checkpoint_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            corpus=root/"corpus.bin"
            corpus.write_bytes(bytes(range(256))*8)
            output=root/"run"
            common=[
                "--data",str(corpus),"--output",str(output),
                "--batch-size","1","--sequence-length","8",
                "--d-model","8","--layers","2",
                "--checkpoint-interval","1","--validation-interval","1",
                "--validation-batches","1","--device","cpu","--precision","fp32",
                "--learning-rate","0.0001","--weight-decay","0.0",
            ]
            self.run_cli([*common,"--steps","2"])
            latest=output/"latest.pt"
            best=output/"best.pt"
            self.assertTrue(latest.is_file())
            self.assertTrue(best.is_file())
            saved=torch.load(latest,map_location="cpu",weights_only=True)
            self.assertEqual(saved["step"],2)
            self.assertEqual(saved["resolved_precision"],"fp32")
            self.assertEqual(saved["config"]["sequence_length"],8)
            self.assertTrue(torch.isfinite(torch.tensor(saved["validation_loss"])))
            self.run_cli([*common,"--steps","3","--resume",str(latest)])
            resumed=torch.load(latest,map_location="cpu",weights_only=True)
            self.assertEqual(resumed["step"],3)
            self.assertEqual(resumed["train_sha256"],saved["train_sha256"])
            self.assertEqual(resumed["validation_sha256"],saved["validation_sha256"])
    def test_separate_train_and_validation_file_cannot_be_same_path(self):
        with tempfile.TemporaryDirectory() as directory:
            corpus=Path(directory)/"corpus.bin"
            corpus.write_bytes(bytes(range(256))*4)
            common=[
                "--data",str(corpus),"--validation-data",str(corpus),
                "--output",str(Path(directory)/"run"),
                "--steps","1","--batch-size","1","--sequence-length","8",
                "--d-model","8","--layers","2","--device","cpu","--precision","fp32",
            ]
            previous=sys.argv
            try:
                sys.argv=["train_sece_byte.py",*common]
                with self.assertRaisesRegex(ValueError,"different files"):
                    train_sece_byte.main()
            finally:
                sys.argv=previous

if __name__=="__main__": unittest.main()
