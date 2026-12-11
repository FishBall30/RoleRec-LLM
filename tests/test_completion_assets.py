from pathlib import Path
import hashlib,json,sys,tempfile,threading,time,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rolerec.downloads import ranges,official_url,assemble,DownloadError
from rolerec.content_features import canonical
from train_retrieval_completion import read_features


class AssetTests(unittest.TestCase):
    def test_ranges_cover_exactly_and_reject_lookalike_hosts(self):
        self.assertEqual(ranges(11,4),[(0,0,3),(1,4,7),(2,8,10)])
        for value in (0,-1,True):
            with self.assertRaises(ValueError):ranges(value)
        for url in ['http://huggingface.co/a','https://huggingface.co.evil.test/a','https://user@huggingface.co/a','https://huggingface.co:444/a']:
            self.assertFalse(official_url(url))
        self.assertTrue(official_url('https://files.pythonhosted.org/a'))

    def test_actual_assembly_rechecks_chunk_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);data=b'actual test bytes';(root/'piece').write_bytes(data)
            sha=hashlib.sha256(data).hexdigest();spec={'size_bytes':len(data),'sha256':sha}
            chunks=[{'chunk_index':0,'start':0,'end':len(data)-1,'partial':'piece','bytes_written':len(data),'sha256':sha}]
            result=assemble(spec,chunks,root,root/'complete',time.monotonic()+30,threading.Event())
            self.assertEqual(result['sha256'],sha)
            with self.assertRaises(DownloadError):assemble(spec,chunks,root,root/'complete',time.monotonic()+30,threading.Event())
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'piece').write_bytes(b'changed')
            with self.assertRaises(DownloadError):assemble(spec,chunks,root,root/'complete',time.monotonic()+30,threading.Event())
            self.assertFalse((root/'complete').exists())

    def test_feature_cache_hash_binding(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);rows=[[1,[1.,0.]],[2,[0.,1.]]]
            (root/'features.json').write_bytes(canonical(rows))
            (root/'metadata.json').write_text(json.dumps({'feature_sha256':hashlib.sha256(canonical(rows)).hexdigest()}))
            self.assertEqual(read_features(root)[0][1],[1.,0.])
            rows[0][1]=[-1.,0.];(root/'features.json').write_bytes(canonical(rows))
            with self.assertRaises(ValueError):read_features(root)
