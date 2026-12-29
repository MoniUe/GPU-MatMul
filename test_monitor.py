"""Run with python -m unittest test_monitor. No GPU load is started."""
import unittest
from unittest.mock import Mock, patch, mock_open
import gpu_bench_gui as app


class MonitorTests(unittest.TestCase):
    @patch.object(app.subprocess, "run")
    def test_cards(self, run):
        run.return_value = Mock(returncode=0, stdout=(
            '22,100,50,47,600,900,245,4,8,100,120,0000:0A:00.0,"Model, A"\n'
            'N/A,100,50,NaN,600,900,245,4,8,100,120,N/A,Model B\n'))
        a, b = app.read_smi()
        self.assertEqual((a["name"], a["bus"], a["temp"]), ("Model, A", 10, 47))
        self.assertEqual((b["name"], b["bus"], b["temp"]), ("Model B", None, None))
        run.return_value.returncode = 1
        self.assertEqual(app.read_smi(), [])

    def test_temperature_guard(self):
        worker = Mock(bus=1, cutoff=82, peak_temp=0, peak_w=0)
        for temp, age in ((82, 0), (None, 0), (50, 5)):
            worker.monitor.snapshot.return_value = [
                dict(bus=1, temp=temp, at=app.time.monotonic()-age)]
            with self.assertRaises(RuntimeError):
                app.CudaLoad.telemetry(worker)

    def test_bad_preferences(self):
        for content in ("[]", "{", "null"):
            with patch("builtins.open", mock_open(read_data=content)):
                self.assertEqual(app.load_prefs(), {})
