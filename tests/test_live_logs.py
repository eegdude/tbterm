import tempfile
import unittest
from pathlib import Path

from tensorboard.compat.proto import event_pb2, summary_pb2, tensor_pb2, types_pb2
from tensorboard.summary.writer.event_file_writer import EventFileWriter

from tbterm.logs import LogStore


class LiveLogsTest(unittest.TestCase):
    def test_discovers_runs_and_reads_flushed_legacy_and_tensor_scalars(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            store = LogStore(root)
            store.refresh()
            self.assertFalse(store.runs)

            train = EventFileWriter(str(root / "experiment" / "train"))
            valid = EventFileWriter(str(root / "experiment" / "valid"))
            try:
                loss = summary_pb2.Summary.Value(tag="loss", simple_value=0.75)
                score = summary_pb2.Summary.Value(
                    tag="accuracy",
                    tensor=tensor_pb2.TensorProto(dtype=types_pb2.DT_FLOAT, float_val=[0.5]),
                )
                score.metadata.plugin_data.plugin_name = "scalars"
                message = summary_pb2.Summary.Value(tag="notes")
                message.metadata.plugin_data.plugin_name = "text"
                message.tensor.dtype = types_pb2.DT_STRING
                message.tensor.string_val.append(b"hello")
                train.add_event(event_pb2.Event(step=1, summary=summary_pb2.Summary(value=[loss])))
                valid.add_event(event_pb2.Event(step=1, summary=summary_pb2.Summary(value=[score, message])))
                train.flush()
                valid.flush()
                store.refresh()

                self.assertEqual(set(store.runs), {"experiment/train", "experiment/valid"})
                self.assertEqual(list(store.runs["experiment/train"]["loss"]), [(1, 0.75)])
                self.assertEqual(set(store.runs["experiment/valid"]), {"accuracy"})
                self.assertEqual(list(store.runs["experiment/valid"]["accuracy"]), [(1, 0.5)])

                # TF event writers typically attach plugin metadata only to the first value.
                score.ClearField("metadata")
                score.tensor.float_val[0] = 0.875
                valid.add_event(event_pb2.Event(step=2, summary=summary_pb2.Summary(value=[score])))
                valid.flush()
                loss.simple_value = 0.25
                train.add_event(event_pb2.Event(step=1, summary=summary_pb2.Summary(value=[loss])))
                train.flush()
                store.refresh()
                store.refresh()

                self.assertEqual(list(store.runs["experiment/valid"]["accuracy"]), [(1, 0.5), (2, 0.875)])
                self.assertEqual(list(store.runs["experiment/train"]["loss"]), [(1, 0.25)])
                self.assertFalse(store.warnings)
            finally:
                train.close()
                valid.close()
