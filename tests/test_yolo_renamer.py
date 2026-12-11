import hashlib
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from yolo_renamer import _render_preview, build_plan, execute_plan


class YoloRenamerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="yolo_日本語_")
        self.root = Path(self.temporary.name)
        self.images = self.root / "入力画像"
        self.labels = self.root / "入力ラベル"
        self.output = self.root / "出力先"
        self.images.mkdir()
        self.labels.mkdir()

    def tearDown(self):
        self.temporary.cleanup()

    def add_pair(self, stem, label="", extension=".jpg"):
        image_path = self.images / f"{stem}{extension}"
        Image.new("RGB", (24, 18), color=(80, 140, 200)).save(image_path)
        label_path = self.labels / f"{stem}.txt"
        label_path.write_text(label, encoding="utf-8")
        return image_path, label_path

    def plan(self, prefix="sample", start=1, digits=3):
        return build_plan(self.images, self.labels, self.output, prefix, start, digits)

    def test_numeric_and_parenthesized_basenames_pair_and_keep_extensions(self):
        self.add_pair("001", "0 0.5 0.5 0.4 0.4\n", ".png")
        self.add_pair("tomato(1)", "1 0.5 0.5 0.25 0.5\n", ".jpeg")
        plan = self.plan("train_tomato")
        self.assertEqual(len(plan.pairs), 2)
        result = execute_plan(plan, lambda *_: None)
        self.assertEqual((result.image_count, result.label_count), (2, 2))
        self.assertTrue((self.output / "images" / "train_tomato_001.png").is_file())
        self.assertTrue((self.output / "images" / "train_tomato_002.jpeg").is_file())
        self.assertTrue((self.output / "labels" / "train_tomato_001.txt").is_file())
        self.assertTrue((self.output / "labels" / "train_tomato_002.txt").is_file())

    def test_japanese_paths_and_empty_label_are_valid(self):
        self.add_pair("画像25", "\n  \n")
        plan = self.plan()
        self.assertEqual(len(plan.pairs), 1)
        self.assertEqual(plan.pairs[0].boxes, ())
        result = execute_plan(plan, lambda *_: None)
        self.assertEqual(result.error_count, 0)

    def test_missing_image_and_missing_label_are_reported_and_skipped(self):
        Image.new("RGB", (24, 18), color=(80, 140, 200)).save(self.images / "image_only.jpg")
        (self.labels / "label_only.txt").write_text("", encoding="utf-8")
        plan = self.plan()
        self.assertEqual(plan.pairs, [])
        reasons = [issue.reason for issue in plan.issues]
        self.assertTrue(any("対応するラベル" in reason for reason in reasons))
        self.assertTrue(any("対応する画像" in reason for reason in reasons))
        self.assertEqual(plan.warning_file_count, 2)

    def test_duplicate_image_basename_with_different_extensions_skips_all_three_files(self):
        self.add_pair("001", "0 0.5 0.5 0.5 0.5\n", ".jpg")
        Image.new("RGB", (24, 18)).save(self.images / "001.png")
        plan = self.plan()
        self.assertEqual(plan.pairs, [])
        duplicate = next(issue for issue in plan.issues if "画像が複数" in issue.reason)
        self.assertEqual(len(duplicate.files), 3)

    def test_preview_draws_boxes_without_changing_source_or_output(self):
        image, _label = self.add_pair("boxed", "2 0.5 0.5 0.5 0.5\n")
        image_before = image.read_bytes()
        plan = self.plan()
        preview = _render_preview(plan.pairs[0])
        self.assertEqual(preview.size, (24, 18))
        self.assertEqual(image.read_bytes(), image_before)
        self.assertFalse(self.output.exists())

    def test_invalid_yolo_formats_and_out_of_bounds_boxes_are_skipped(self):
        bad_labels = {
            "bad_class": "cat 0.5 0.5 0.2 0.2\n",
            "bad_number": "0 0.5 nope 0.2 0.2\n",
            "bad_range": "0 0.5 0.5 1.2 0.2\n",
            "outside": "0 0.1 0.5 0.4 0.2\n",
            "segmentation": "0 0.1 0.2 0.3 0.4 0.5\n",
        }
        for stem, content in bad_labels.items():
            self.add_pair(stem, content)
        self.add_pair("good", "")
        plan = self.plan()
        self.assertEqual([pair.image.stem for pair in plan.pairs], ["good"])
        self.assertEqual(len(plan.issues), len(bad_labels))
        self.assertEqual(plan.warning_file_count, len(bad_labels) * 2)

    def test_number_start_and_width_are_configurable(self):
        self.add_pair("one")
        self.add_pair("two")
        plan = self.plan(prefix="001", start=5, digits=4)
        self.assertEqual([pair.new_stem for pair in plan.pairs], ["001_0005", "001_0006"])

    def test_existing_outputs_resume_after_highest_number_without_overwrite(self):
        self.add_pair("new_image")
        images_output = self.output / "images"
        labels_output = self.output / "labels"
        images_output.mkdir(parents=True)
        labels_output.mkdir()
        old_image = images_output / "sample_001.jpg"
        old_label = labels_output / "sample_004.txt"
        old_image.write_bytes(b"keep existing image bytes")
        old_label.write_text("keep existing label", encoding="utf-8")

        plan = self.plan(start=1)
        self.assertEqual([pair.new_stem for pair in plan.pairs], ["sample_005"])
        result = execute_plan(plan, lambda *_: None)

        self.assertEqual((result.image_count, result.label_count), (1, 1))
        self.assertEqual(old_image.read_bytes(), b"keep existing image bytes")
        self.assertEqual(old_label.read_text(encoding="utf-8"), "keep existing label")
        self.assertTrue((images_output / "sample_005.jpg").is_file())
        self.assertTrue((labels_output / "sample_005.txt").is_file())

    def test_one_existing_output_folder_is_reused_and_missing_folder_is_created(self):
        self.add_pair("new_image")
        for existing_name in ("images", "labels"):
            with self.subTest(existing_name=existing_name):
                output = self.root / f"出力_{existing_name}"
                existing = output / existing_name
                existing.mkdir(parents=True)
                suffix = ".jpg" if existing_name == "images" else ".txt"
                sentinel = existing / f"sample_002{suffix}"
                sentinel.write_bytes(b"keep")

                plan = build_plan(self.images, self.labels, output, "sample", 1, 3)
                self.assertEqual([pair.new_stem for pair in plan.pairs], ["sample_003"])
                result = execute_plan(plan, lambda *_: None)

                self.assertEqual(result.error_count, 0)
                self.assertEqual(sentinel.read_bytes(), b"keep")
                self.assertTrue((output / "images").is_dir())
                self.assertTrue((output / "labels").is_dir())

    def test_output_subfolders_cannot_overlap_input_folders(self):
        source_root = self.root / "source_root"
        nested_images = source_root / "images"
        nested_labels = source_root / "labels"
        nested_images.mkdir(parents=True)
        nested_labels.mkdir()
        Image.new("RGB", (12, 12)).save(nested_images / "same.jpg")
        (nested_labels / "same.txt").write_text("", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "重なっています"):
            build_plan(nested_images, nested_labels, source_root, "sample", 1, 3)

    def test_copy_does_not_modify_source_files_and_keeps_image_bytes(self):
        image, label = self.add_pair("source", "0 0.5 0.5 0.4 0.4\n")
        image_before = hashlib.sha256(image.read_bytes()).digest()
        label_before = hashlib.sha256(label.read_bytes()).digest()
        plan = self.plan()
        execute_plan(plan, lambda *_: None)
        self.assertEqual(image.read_bytes(), (self.output / "images" / "sample_001.jpg").read_bytes())
        self.assertEqual(image_before, hashlib.sha256(image.read_bytes()).digest())
        self.assertEqual(label_before, hashlib.sha256(label.read_bytes()).digest())

    def test_large_batch_reports_progress_and_completes_all_pairs(self):
        for index in range(120):
            self.add_pair(f"image_{index:04d}")
        plan = self.plan()
        self.assertEqual(len(plan.pairs), 120)
        progress = []
        result = execute_plan(plan, lambda current, total, name: progress.append((current, total, name)))
        self.assertEqual((result.image_count, result.label_count), (120, 120))
        self.assertEqual(progress[-1][0:2], (120, 120))


if __name__ == "__main__":
    unittest.main()

