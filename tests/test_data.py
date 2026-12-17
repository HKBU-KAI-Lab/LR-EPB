import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from lrep.data import heldout, splits


class Inputs(unittest.TestCase):
    def test_fineweb_split(self):
        with TemporaryDirectory() as d:
            base = Path(d) / "data"
            base.mkdir()
            shards = [base / f"train-{i:05d}-of-00100.parquet" for i in range(100)]
            for path in reversed(shards):
                path.touch()
            (base / "unrelated.parquet").touch()
            self.assertEqual(splits(d, "fineweb"), (shards[:99], [shards[99]]))
            shards[99].unlink()
            with self.assertRaises(FileNotFoundError):
                splits(d, "fineweb")

    def test_c4_split(self):
        with TemporaryDirectory() as d:
            base = Path(d) / "en"
            base.mkdir()
            train = [base / f"c4-train.{i:05d}-of-01024.json.gz" for i in range(81)]
            val = [base / f"c4-validation.{i:05d}-of-00008.json.gz" for i in range(8)]
            for path in train + val:
                path.touch()
            self.assertEqual(splits(d, "c4"), (train[:80], val))
            train[0].unlink()
            self.assertEqual(heldout(d, "c4"), val)
            with self.assertRaises(FileNotFoundError):
                splits(d, "c4")

    def test_local_inputs(self):
        with TemporaryDirectory() as d:
            train = Path(d) / "train.parquet"
            val = Path(d) / "validation.parquet"
            train.touch()
            val.touch()
            self.assertEqual(splits(d, "local"), ([train], [val]))
            self.assertEqual(heldout(d, "local"), [val])

    def test_shuffled_partition(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from datasets.distributed import split_dataset_by_node

        from lrep.data import stream

        with TemporaryDirectory() as d:
            files = [Path(d) / f"{i}.parquet" for i in range(3)]
            for i, p in enumerate(files):
                pq.write_table(
                    pa.table({"text": [str(i * 8 + j) for j in range(8)]}), p
                )

            def read(rank):
                ds = split_dataset_by_node(
                    stream(files, "fineweb", True), rank=rank, world_size=2
                )
                return [row["text"] for row in ds]

            a, b = read(0), read(1)
            self.assertEqual(a, read(0))
            self.assertFalse(set(a) & set(b))
            self.assertEqual(set(a + b), set(map(str, range(24))))

    def test_local_validation_is_separate(self):
        with TemporaryDirectory() as d:
            train = Path(d) / "train.parquet"
            valid = Path(d) / "validation.parquet"
            train.touch()
            valid.hardlink_to(train)
            with self.assertRaises(ValueError):
                splits(d, "local")
