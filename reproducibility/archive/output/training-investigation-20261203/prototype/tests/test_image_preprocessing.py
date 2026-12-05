"""Pixel identity and cache boundaries for optional matched teacher resolution."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F

from distillation.config import Config, fingerprint, protocol
from distillation.image_preprocessing import image_tensor, RESIZE_PREPROCESSING
from distillation.prepare import initialize_output


class TeacherImagePolicyTests(unittest.TestCase):
    def test_non_square_pixels_equal_original_dpo_resize_crop_for_both_orientations(self):
        # Rectangular inputs exercise both resize branches, odd-size rounding,
        # and the crop offset. A nonuniform pattern detects crop/resize changes.
        with tempfile.TemporaryDirectory() as temp:
            for height, width in ((9, 17), (17, 9)):
                pixels = ((np.arange(height * width * 3).reshape(height, width, 3) * 17) % 256).astype(np.uint8)
                path = Path(temp) / f'{height}-{width}.png'
                Image.fromarray(pixels).save(path)
                before = path.read_bytes()
                native = torch.from_numpy(pixels).permute(2, 0, 1)[None].float() / 255
                size = ((8, int(8 * width / height)) if height <= width
                        else (int(8 * height / width), 8))
                resized = F.interpolate(native, size=size, mode='bilinear',
                                        align_corners=False, antialias=True)
                top, left = (size[0] - 8) // 2, (size[1] - 8) // 2
                expected = resized[:, :, top:top+8, left:left+8]
                with self.subTest(shape=(height, width)):
                    torch.testing.assert_close(image_tensor(path), native, rtol=0, atol=0)
                    torch.testing.assert_close(image_tensor(path, 8), expected, rtol=0, atol=0)
                    self.assertEqual(path.read_bytes(), before)

    def test_exif_orientation_precedes_resize_and_rgb_conversion(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'oriented.png'
            pixels = np.arange(7 * 13, dtype=np.uint8).reshape(7, 13)
            image = Image.fromarray(pixels)
            exif = image.getexif()
            exif[274] = 6
            image.save(path, exif=exif)
            with Image.open(path) as stored:
                expected_pixels = np.asarray(ImageOps.exif_transpose(stored).convert('RGB')).copy()
            expected = torch.from_numpy(expected_pixels).permute(2, 0, 1)[None].float() / 255
            torch.testing.assert_close(image_tensor(path), expected, rtol=0, atol=0)
            self.assertEqual(image_tensor(path).shape, (1, 3, 13, 7))
            for invalid in (0, -1, True, 2.5):
                with self.subTest(resolution=invalid), self.assertRaisesRegex(ValueError, 'positive integer'):
                    image_tensor(path, invalid)

    def test_default_preserves_all_historical_protocol_fingerprints(self):
        cases = (
            (Config(), 'b2e9e0e8154c0eb3b1f25e159123a355b4c63d977cde95ff0ce227138c88a647'),
            (Config(teacher_source='cached_comparisons', geometry_anchors='balanced'),
             'fb85298a5c615bc66c5af484c0fac5be5868c317bdf8aa22f16bc996a8e9a12d'),
            (Config(strict_numerics=True), '1c2f4d8668f76f8d9e81c8045743cc7a119c00429c2bcbb24be7776a83ac89f4'),
            (Config(teacher_source='cached_comparisons', geometry_anchors='balanced_fill',
                    variable_teacher_samples=True, strict_numerics=True),
             'a39a727f76b51745d325bb65d77a82cf9860f084785bfce71a257eba1c79cd80'))
        for cfg, expected in cases:
            with self.subTest(version=protocol(cfg, ['test prompt'])['version']):
                self.assertEqual(fingerprint(protocol(cfg, ['test prompt'])), expected)
                self.assertNotIn('teacher_image_policy', protocol(cfg, ['test prompt']))

    def test_policy_has_distinct_geometry_identity_and_rejects_existing_native_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = Config(output=temp, teacher_source='cached_comparisons', student_resolution=256)
            initialize_output(cfg, ['test prompt'])
            changed = replace(cfg, teacher_image_policy='student_resolution')
            spec = protocol(changed, ['test prompt'])
            self.assertEqual(spec['version'], 5)
            self.assertEqual(spec['teacher_image_policy'], 'student_resolution')
            self.assertEqual(spec['teacher_image_preprocessing'], RESIZE_PREPROCESSING)
            self.assertEqual(spec['teacher_input_resolution'], 256)
            self.assertNotEqual(fingerprint(spec), fingerprint(protocol(cfg, ['test prompt'])))
            with self.assertRaisesRegex(ValueError, 'Cache protocol changed'):
                initialize_output(changed, ['test prompt'])

    def test_configuration_rejects_unknown_or_unimplemented_generated_policy(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'config.json'
            cfg = Config(teacher_source='cached_comparisons', teacher_image_policy='student_resolution')
            path.write_text(json.dumps(cfg.to_dict()))
            self.assertEqual(Config.load(path).teacher_image_policy, 'student_resolution')
            for changes in ({'teacher_image_policy': 'other'}, {'teacher_source': 'generated'}):
                path.write_text(json.dumps({**cfg.to_dict(), **changes}))
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    Config.load(path)


if __name__ == '__main__':
    unittest.main()
