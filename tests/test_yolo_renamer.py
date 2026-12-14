import hashlib
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from yolo_renamer import DEFAULT_SETTINGS, _render_preview, build_plan, execute_plan, load_settings, save_settings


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

    def plan(self, prefix="sample", start=1, digits=3, folder_name="renamed_dataset"):
        return build_plan(self.images, self.labels, self.output, prefix, start, digits, folder_name)

    def test_numeric_and_parenthesized_basenames_pair_and_keep_extensions(self):
        self.add_pair("001", "0 0.5 0.5 0.4 0.4\n", ".png")
        self.add_pair("tomato(1)", "1 0.5 0.5 0.25 0.5\n", ".jpeg")
        plan = self.plan("train_tomato")
        self.assertEqual(len(plan.pairs), 2)
        result = execute_plan(plan, lambda *_: None)
        self.assertEqual((result.image_count, result.label_count), (2, 2))
        dataset = self.output / "renamed_dataset"
        self.assertTrue((dataset / "images" / "train_tomato_001.png").is_file())
        self.assertTrue((dataset / "images" / "train_tomato_002.jpeg").is_file())
        self.assertTrue((dataset / "labels" / "train_tomato_001.txt").is_file())
        self.assertTrue((dataset / "labels" / "train_tomato_002.txt").is_file())

    def test_japanese_paths_and_empty_label_are_valid(self):
        self.add_pair("画像25", "\n  \n")
        plan = self.plan()
        self.assertEqual(len(plan.pairs), 1)
        self.assertEqual(plan.pairs[0].boxes, ())
        result = execute_plan(plan, lambda *_: None)
        self.assertEqual(result.error_count, 0)

    def test_image_only_mode_outputs_images_without_label_files(self):
        for name in ("image_a", "image_b"):
            Image.new("RGB", (24, 18), color=(80, 140, 200)).save(self.images / f"{name}.png")
        plan = build_plan(self.images, None, self.output, "photos", 7, 3)
        self.assertIsNone(plan.label_dir)
        self.assertEqual([pair.new_stem for pair in plan.pairs], ["photos_007", "photos_008"])
        self.assertTrue(all(pair.label is None for pair in plan.pairs))

        result = execute_plan(plan, lambda *_: None)
        self.assertEqual((result.image_count, result.label_count, result.error_count), (2, 0, 0))
        dataset = self.output / "renamed_dataset"
        self.assertTrue((dataset / "images" / "photos_007.png").is_file())
        self.assertTrue((dataset / "images" / "photos_008.png").is_file())
        self.assertFalse((dataset / "labels").exists())

    def test_custom_output_folder_name_contains_images_and_labels(self):
        self.add_pair("one")
        plan = self.plan(folder_name="tomato_reviewed")
        self.assertEqual(plan.dataset_dir, self.output / "tomato_reviewed")
        execute_plan(plan, lambda *_: None)
        self.assertTrue((self.output / "tomato_reviewed" / "images" / "sample_001.jpg").is_file())
        self.assertTrue((self.output / "tomato_reviewed" / "labels" / "sample_001.txt").is_file())

    def test_last_used_folders_and_naming_settings_are_saved_and_restored(self):
        config = self.root / "設定" / "settings.json"
        expected = {
            "image_dir": str(self.images),
            "label_dir": str(self.labels),
            "output_dir": str(self.output),
            "output_folder_name": "custom_export",
            "image_only": "1",
            "prefix": "日本語_dataset",
            "start_number": "17",
            "digits": "4",
        }
        save_settings(expected, config)
        self.assertEqual(load_settings(config), expected)

    def test_invalid_settings_file_falls_back_to_defaults(self):
        config = self.root / "settings.json"
        config.write_text("{ invalid json", encoding="utf-8")
        self.assertEqual(load_settings(config), DEFAULT_SETTINGS)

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
        result = execute_plan(plan, lambda *_: None)
        self.assertEqual((result.image_count, result.label_count), (2, 2))
        dataset = self.output / "renamed_dataset"
        self.assertTrue((dataset / "images" / "001_0005.jpg").is_file())
        self.assertTrue((dataset / "labels" / "001_0006.txt").is_file())

    def test_existing_output_images_or_labels_folder_stops_without_overwrite(self):
        self.add_pair("ok")
        for existing_name in ("images", "labels"):
            with self.subTest(existing_name=existing_name):
                output = self.root / f"出力_{existing_name}"
                dataset = output / "renamed_dataset"
                existing = dataset / existing_name
                existing.mkdir(parents=True)
                sentinel = existing / "keep.txt"
                sentinel.write_text("keep", encoding="utf-8")
                plan = build_plan(self.images, self.labels, output, "sample", 1, 3)
                self.assertTrue(plan.output_block_reason)
                with self.assertRaises(FileExistsError):
                    execute_plan(plan, lambda *_: None)
                self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
                other_name = "labels" if existing_name == "images" else "images"
                self.assertFalse((dataset / other_name).exists())

    def test_output_subfolders_cannot_overlap_input_folders(self):
        source_root = self.root / "source_root"
        nested_images = source_root / "images"
        nested_labels = source_root / "labels"
        nested_images.mkdir(parents=True)
        nested_labels.mkdir()
        Image.new("RGB", (12, 12)).save(nested_images / "same.jpg")
        (nested_labels / "same.txt").write_text("", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "重なっています"):
            build_plan(nested_images, nested_labels, nested_images, "sample", 1, 3)

    def test_copy_does_not_modify_source_files_and_keeps_image_bytes(self):
        image, label = self.add_pair("source", "0 0.5 0.5 0.4 0.4\n")
        image_before = hashlib.sha256(image.read_bytes()).digest()
        label_before = hashlib.sha256(label.read_bytes()).digest()
        plan = self.plan()
        execute_plan(plan, lambda *_: None)
        self.assertEqual(image.read_bytes(), (self.output / "renamed_dataset" / "images" / "sample_001.jpg").read_bytes())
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

