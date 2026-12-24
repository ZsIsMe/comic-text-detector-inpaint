"""SFX routing uses class masks and preserves saved manual decisions."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

import bubble_solid as bubble
import detect_solid_inpaint_folder as pipeline
import project_store as store
from rfdetr_detector import RfDetrSegDetector


class ForceSfxTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.weights = self.root / 'mock.safetensors'
        self.weights.write_bytes(b'mocked weights')
        self.image = np.full((180, 220, 3), 240, np.uint8)
        self.masks = np.zeros((2, 180, 220), bool)
        self.masks[0, 50:60, 50:60] = True
        self.masks[1, 100:110, 140:150] = True
        self.image[np.any(self.masks, axis=0)] = 0
        self.path = str(self.root / 'page.png')
        cv2.imwrite(self.path, self.image)
        self.paths = pipeline._ensure_dirs(str(self.root))
        bubble.save_settings(self.paths['raw'], False, 2)

    def detector(self, **params):
        detector = RfDetrSegDetector(self.weights, device='cpu', **params)
        detector._model = MagicMock()
        detector._model.predict.return_value = SimpleNamespace(
            class_id=[0, 1], confidence=[.9, .9], mask=self.masks)
        return detector

    def test_solid_background_sfx_is_other_and_regular_text_stays_solid(self):
        detector = self.detector(force_sfx_other=True, inpaint_mask_dilate=6)
        pipeline.process_image_with_detector(self.path, self.paths, detector)
        detector._model.predict.assert_called_once()
        page = pipeline.read_page_state(self.paths, self.path)
        self.assertEqual(page['other'][105, 145], 255)
        self.assertEqual(page['overlay'][105, 145, 3], 0)
        self.assertEqual(page['other'][98, 138], 255)
        self.assertEqual(page['overlay'][55, 55, 3], 255)

    def test_default_and_text_only_do_not_force_sfx(self):
        for params in ({}, {'force_sfx_other': True, 'mask_mode': 'text'}):
            with self.subTest(params=params):
                pipeline.process_image_with_detector(self.path, self.paths, self.detector(**params))
                page = pipeline.read_page_state(self.paths, self.path)
                self.assertEqual(page['other'][105, 145], 0)
                self.assertEqual(page['overlay'][105, 145, 3],
                                 0 if params.get('mask_mode') == 'text' else 255)

    def test_forced_sfx_overrides_direct_white_without_becoming_solid_seed(self):
        polygon = np.array([[100, 70], [190, 70], [190, 150], [100, 150]], np.float32)
        mask = self.masks[1].astype(np.uint8) * 255
        for direct_white in (False, True):
            overlay, other, _, diagnostics = pipeline._solid_overlay_from_mask(
                self.image, mask, [polygon], bubble_direct_white=direct_white,
                force_sfx_mask=mask)
            self.assertEqual(other[105, 145], 255)
            self.assertEqual(overlay[105, 145, 3], 0)
            self.assertEqual(diagnostics['solid_bubbles'], int(direct_white))
            if not direct_white:
                self.assertFalse(np.any(overlay))

    def test_manual_fill_and_erase_survive_reclassification_with_saved_option(self):
        page = store.empty_page(self.image.shape[:2])
        page['overlay'][103, 143] = [12, 34, 56, 255]
        page['edited'][103, 143:145] = 255
        store.save_page(self.paths, self.path, page)
        store.update_project(self.paths['raw'], detector='rfdetr',
                             detector_params={'force_sfx_other': True})
        detector = self.detector(force_sfx_other=True)
        with patch.object(pipeline, 'create_detector', return_value=detector) as factory:
            pipeline.regenerate_image_from_mask(self.path, self.paths, reclassify=True)
        factory.assert_called_once_with('rfdetr', {'force_sfx_other': True})
        after = pipeline.read_page_state(self.paths, self.path)
        np.testing.assert_array_equal(after['overlay'][103, 143], [12, 34, 56, 255])
        self.assertEqual(after['other'][103, 143], 0)
        self.assertEqual(after['other'][103, 144], 0)
        self.assertEqual(after['overlay'][103, 144, 3], 0)
        self.assertEqual(after['other'][105, 145], 255)


if __name__ == '__main__':
    unittest.main()
