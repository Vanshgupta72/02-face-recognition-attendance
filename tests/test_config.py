import unittest

from src.config import Settings


class SettingsValidationTests(unittest.TestCase):
    def test_default_settings_are_valid(self):
        self.assertIsInstance(Settings().validate(), Settings)

    def test_rejects_non_finite_thresholds(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    Settings(recognition_distance_threshold=value).validate()

    def test_rejects_invalid_camera_configuration(self):
        with self.assertRaises(ValueError):
            Settings(camera_index=-1).validate()
        with self.assertRaises(ValueError):
            Settings(camera_width=0).validate()


if __name__ == "__main__":
    unittest.main()
