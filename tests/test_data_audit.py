import importlib.util
import io
import unittest
from pathlib import Path
from PIL import Image

spec=importlib.util.spec_from_file_location('audit_data',Path(__file__).resolve().parents[1]/'tools/audit_data.py')
audit=importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class AnnotationAuditTests(unittest.TestCase):
    def test_original_and_augmented_names_group_together(self):
        self.assertEqual(audit.family('JD_home_10.jpg'),audit.family('JD_home_10_jpg.rf.deadbeef.jpg'))
        self.assertNotEqual(audit.family('JD_home_10.jpg'),audit.family('JD_home_11.jpg'))

    def test_missing_images_are_reported_and_trunks_are_not_fruit(self):
        data={'categories':[{'id':7,'name':'fruit'},{'id':9,'name':'trunk'}],
              'images':[{'id':1,'file_name':'JD_home_1.jpg','width':10,'height':10},
                        {'id':2,'file_name':'missing.jpg','width':10,'height':10}],
              'annotations':[{'id':1,'image_id':1,'category_id':7,'bbox':[1,1,3,3],'segmentation':[[1,1,4,1,4,4]]},
                             {'id':2,'image_id':1,'category_id':9,'bbox':[1,1,3,3],'segmentation':[[1,1,4,1,4,4]]}]}
        buf=io.BytesIO(); Image.new('RGB',(10,10)).save(buf,format='JPEG')
        result,_=audit.coco(data,'fixture','train',lambda _:buf.getvalue(),lambda n:n!='missing.jpg')
        self.assertEqual(result['missing_images'],['missing.jpg'])
        self.assertEqual(result['splits']['train']['classes'],{'fruit':1,'trunk':1})
        self.assertEqual(result['geometry_or_read_errors'],{})

    def test_leakage_checks_distinguish_variants_from_exact_duplicates(self):
        rows=[{'name':'a.jpg','family':'a','split':'train','sha256':'one'},
              {'name':'a.rf.variant.jpg','family':'a','split':'test','sha256':'two'}]
        self.assertEqual(len(audit.overlaps(rows,'family')),1)
        self.assertEqual(audit.overlaps(rows,'sha256'),[])

    def test_bad_geometry_is_flagged(self):
        self.assertIn('malformed_polygon',audit.polygon_errors([[1,2,3]],10,10))
        self.assertIn('polygon_out_of_bounds',audit.polygon_errors([[0,0,20,0,0,20]],10,10))
        self.assertIn('zero_area_polygon',audit.polygon_errors([[1,1,2,2,3,3]],10,10))


if __name__=='__main__': unittest.main()
