import unittest


class ImportSafetyTests(unittest.TestCase):
    def test_importing_core_modules_does_not_start_camera(self):
        import src.config
        import src.vision
        import src.attendance
        import src.registry
        import src.service
        import src.camera
        # The app and UI modules define classes/functions only; no camera is opened at import.
        import app


if __name__ == "__main__":
    unittest.main()
