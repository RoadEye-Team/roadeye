"""분할 TAR/ZIP 경계와 좌표 변환의 중요한 실패 조건 회귀 검사."""

import io
import itertools
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

from archive_io import open_zip
from prepare_starter import convert_box


def fixture_zip():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as z:
        z.writestr("labels/한글.json", '{"value": "ok"}')
        z.writestr("images/data.bin", b"1234567890" * 100)
    return buf.getvalue()


def make_tar(path, data, offset_style=True, broken=False):
    boundaries = [0, 37, 113, len(data)]
    with tarfile.open(path, "w") as t:
        for i, (start, end) in enumerate(itertools.pairwise(boundaries)):
            if broken and i == 1:
                continue
            number = start if offset_style else i
            info = tarfile.TarInfo("folder/data.zip.part" + str(number))
            info.size = end - start
            t.addfile(info, io.BytesIO(data[start:end]))


class ArchiveTests(unittest.TestCase):
    def test_read_plain_zip(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "data.zip"
            p.write_bytes(fixture_zip())
            with open_zip(p) as z:
                self.assertEqual(z.read("images/data.bin"), b"1234567890" * 100)

    def test_tar_false_zip_signature_and_part_boundaries(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "download.tar"
            make_tar(p, fixture_zip())
            # TAR 중앙의 ZIP 때문에 is_zipfile 결과만으로 분기하면 안 됩니다.
            self.assertTrue(zipfile.is_zipfile(p))
            with open_zip(p) as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(z.read("images/data.bin"), b"1234567890" * 100)
                self.assertEqual(z.read("labels/한글.json").decode(), '{"value": "ok"}')

    def test_index_numbered_parts(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "download.tar"
            make_tar(p, fixture_zip(), offset_style=False)
            with open_zip(p) as z:
                self.assertIsNone(z.testzip())

    def test_missing_part_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "download.tar"
            make_tar(p, fixture_zip(), broken=True)
            with self.assertRaises(ValueError), open_zip(p):
                pass

    def test_corrupted_payload_rejected(self):
        data = bytearray(fixture_zip())
        i = data.index(b"1234567890")
        data[i] ^= 1
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "download.tar"
            make_tar(p, bytes(data))
            with open_zip(p) as z:
                self.assertEqual(z.testzip(), "images/data.bin")


class BoxTests(unittest.TestCase):
    def test_known_box_center(self):
        self.assertEqual(convert_box([10, 20, 30, 40], 100, 200), (0.25, 0.2, 0.3, 0.2))

    def test_invalid_geometry_rejected(self):
        for box in (
            [-1, 0, 2, 2],
            [99, 0, 2, 2],
            [0, 0, 0, 2],
            [0, 0, 2, float("nan")],
        ):
            with self.subTest(box=box), self.assertRaises(ValueError):
                convert_box(box, 100, 100)


if __name__ == "__main__":
    unittest.main()
