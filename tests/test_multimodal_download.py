from pathlib import Path
import hashlib
import sys
import unittest
from urllib.request import Request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from fetch_multimodal_assets import ResourceRedirects, allowed_url, valid


class MultimodalDownloadTests(unittest.TestCase):
    def test_redirect_rejects_plaintext_credentials_and_lookalike(self):
        for url in ('http://upload.wikimedia.org/a', 'https://upload.wikimedia.org.evil.test/a',
                    'https://user@upload.wikimedia.org/a', 'https://upload.wikimedia.org:444/a'):
            self.assertFalse(allowed_url(url))
            with self.assertRaises(ValueError):
                ResourceRedirects().redirect_request(Request('https://huggingface.co/a'), None, 302, '', {}, url)
        self.assertTrue(allowed_url('https://upload.wikimedia.org/a'))

    def test_official_hash_and_length_both_required(self):
        data = b'original sample'
        spec = {'size_bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
        self.assertTrue(valid(data, spec))
        self.assertFalse(valid(data + b'!', spec))
        self.assertFalse(valid(b'changed! sample', spec))
