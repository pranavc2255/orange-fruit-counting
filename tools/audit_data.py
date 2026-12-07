"""Read-only source audit for the discovered fruit data; writes reports/previews only."""
import argparse
import collections
import hashlib
import io
import itertools
import json
import math
import re
import statistics
import zipfile
from pathlib import Path, PurePosixPath

from PIL import Image, ImageDraw


def family(name):
    stem = Path(name).name.lower()
    stem = re.sub(r'(?:_jpg|_jpeg|_png)?\.rf\.[^.]+', '', stem)
    return re.sub(r'\.(jpg|jpeg|png)$', '', stem)


def domain(name):
    name = family(name)
    return 'JD_home' if name.startswith('jd_home_') else 'tenniscourt' if name.startswith('tenniscourt') else 'other'


def polygon_errors(polygons, width, height):
    errors = collections.Counter()
    if not isinstance(polygons, list):
        return {'non_polygon_segmentation': 1}
    for p in polygons:
        if not isinstance(p, list) or len(p) < 6 or len(p) % 2:
            errors['malformed_polygon'] += 1
            continue
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in p):
            errors['nonfinite_polygon'] += 1
            continue
        if any(x < -1 or x > width + 1 or y < -1 or y > height + 1 for x, y in zip(p[::2], p[1::2])):
            errors['polygon_out_of_bounds'] += 1
        area = abs(sum(x1*y2-x2*y1 for (x1,y1),(x2,y2) in zip(list(zip(p[::2],p[1::2])), list(zip(p[2::2]+p[:1],p[3::2]+p[1:2]))))) / 2
        if area <= 0:
            errors['zero_area_polygon'] += 1
    return dict(errors)


def summarize(records):
    splits = {}
    for split in sorted({r['split'] for r in records}):
        rows = [r for r in records if r['split'] == split]
        counts = [r['classes'].get('fruit', 0) for r in rows]
        cats = collections.Counter()
        for r in rows:
            cats.update(r['classes'])
        splits[split] = {'images': len(rows), 'original_filename_groups': len({r['family'] for r in rows}),
                         'classes': dict(cats), 'sources': dict(collections.Counter(r['domain'] for r in rows)),
                         'zero_fruit_images': counts.count(0),
                         'fruit_count_min_median_max': [min(counts), statistics.median(counts), max(counts)] if counts else []}
    return splits


def overlaps(records, field):
    groups = collections.defaultdict(list)
    for r in records:
        if r.get(field):
            groups[r[field]].append(r)
    return [{'key': key, 'images': [r['name'] for r in rows], 'splits': sorted({r['split'] for r in rows})}
            for key, rows in groups.items() if len({r['split'] for r in rows}) > 1]


def coco(j, label_source, split, read_image, image_present):
    categories = {c['id']: c['name'] for c in j.get('categories', [])}
    ann = collections.defaultdict(list)
    images = {i['id']: i for i in j['images']}
    errors = collections.Counter()
    if len(images) != len(j['images']): errors['duplicate_image_ids'] += len(j['images']) - len(images)
    for a in j['annotations']:
        if a['image_id'] not in images: errors['orphan_annotation'] += 1
        if a['category_id'] not in categories: errors['unknown_category'] += 1
        ann[a['image_id']].append(a)
    records = []
    preview = None
    for im in j['images']:
        name = im['file_name']
        cats = collections.Counter()
        for a in ann[im['id']]:
            cats[categories.get(a['category_id'], str(a['category_id']))] += 1
            errors.update(polygon_errors(a.get('segmentation', []), im['width'], im['height']))
            box = a.get('bbox', [])
            if len(box) != 4 or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in box) or box[2] <= 0 or box[3] <= 0:
                errors['invalid_bbox'] += 1
            elif box[0] < -1 or box[1] < -1 or box[0]+box[2] > im['width']+1 or box[1]+box[3] > im['height']+1:
                errors['bbox_out_of_bounds'] += 1
        r = {'name': name, 'family': family(name), 'domain': domain(name), 'split': split,
             'classes': dict(cats), 'annotation_dimensions': [im['width'], im['height']], 'present': image_present(name)}
        if r['present']:
            try:
                raw = read_image(name)
                r['sha256'] = hashlib.sha256(raw).hexdigest()
                with Image.open(io.BytesIO(raw)) as image:
                    r['actual_dimensions'] = list(image.size)
                    image.verify()
                if r['actual_dimensions'] != r['annotation_dimensions']: errors['image_dimension_mismatch'] += 1
                if preview is None and cats.get('fruit') and domain(name) != 'other':
                    preview = (raw, ann[im['id']], categories, name)
            except Exception as ex:
                errors['unreadable_image'] += 1
                r['read_error'] = str(ex)
        records.append(r)
    return {'source': label_source, 'format': 'COCO', 'categories': categories, 'splits': summarize(records),
            'missing_images': [r['name'] for r in records if not r['present']], 'geometry_or_read_errors': dict(errors),
            'records': records}, preview


def preview_coco(item, title):
    raw, anns, categories, name = item
    im = Image.open(io.BytesIO(raw)).convert('RGB')
    old_w, old_h = im.size
    im.thumbnail((700, 400))
    draw = ImageDraw.Draw(im)
    for a in anns:
        label = categories.get(a['category_id'])
        color = '#ffff00' if label == 'fruit' else '#00dfff'
        for poly in a.get('segmentation', []):
            if isinstance(poly, list) and len(poly) >= 6 and len(poly) % 2 == 0:
                points = [(x*im.width/old_w, y*im.height/old_h) for x,y in zip(poly[::2],poly[1::2])]
                draw.line(points+[points[0]], fill=color, width=2)
    panel = Image.new('RGB', (720, 455), '#20252b')
    panel.paste(im, (10, 50))
    d = ImageDraw.Draw(panel)
    d.text((10, 8), title, fill='white')
    d.text((10, 25), name[:85], fill='white')
    return panel


def audit(archive, backup_root, out):
    out.mkdir(parents=True, exist_ok=True)
    report = {'archive': {}, 'datasets': [], 'comparison': [], 'limitations': [
        'Geometry checks cover finite coordinates, bounds and nonzero area, not polygon self-intersections.',
        'Filename-family matching indicates shared source frames, not byte-identical images after resizing/augmentation.',
        'No systematic perceptual near-duplicate or independent-tree assessment has been completed.',
        'Previews are a sample, not a full manual review of annotation completeness.']}
    previews = []
    archive_hash=hashlib.sha256()
    with archive.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''): archive_hash.update(chunk)
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        by_name = collections.defaultdict(list)
        for n in names:
            if n.lower().endswith(('.jpg', '.jpeg', '.png')): by_name[PurePosixPath(n).name.lower()].append(n)
        report['archive'] = {'path': str(archive), 'sha256':archive_hash.hexdigest(), 'bytes': archive.stat().st_size, 'entries': len(names),
            'extensions': dict(collections.Counter(PurePosixPath(n).suffix.lower() for n in names)),
            'image_folders': dict(collections.Counter(str(PurePosixPath(n).parent) for n in names if n.lower().endswith(('.jpg','.jpeg','.png')))),
            'fruit_named_unique_images': len({n for n in by_name if domain(n) != 'other'}),
            'weight_files': [{'name': n, 'bytes': z.getinfo(n).file_size} for n in names if n.endswith('.h5')]}
        for n in names:
            if not n.endswith('.json'): continue
            j = json.loads(z.read(n))
            if isinstance(j, dict) and {'images','annotations','categories'} <= j.keys():
                d, p = coco(j, 'ZIP:'+n, 'archive', lambda name: z.read(by_name[Path(name).name.lower()][0]), lambda name: Path(name).name.lower() in by_name)
                report['datasets'].append(d)
                if p and len(previews) < 2:
                    visible=sum(p[2].get(a['category_id'])=='fruit' for a in p[1])
                    previews.append(preview_coco(p,'ZIP COCO / pictured image: '+str(visible)+' fruit instances'))
            elif isinstance(j,dict) and j and all(isinstance(v,dict) and 'regions' in v for v in j.values()):
                records = []
                for key, v in j.items():
                    regions = v['regions'].values() if isinstance(v['regions'],dict) else v['regions']
                    cats = collections.Counter(r.get('region_attributes',{}).get('label','unlabeled') for r in regions)
                    name = v.get('filename',key)
                    records.append({'name':name,'family':family(name),'domain':domain(name),'split':'archive','classes':dict(cats),'present':name.lower() in by_name})
                report['datasets'].append({'source':'ZIP:'+n,'format':'VIA','splits':summarize(records),'missing_images':[r['name'] for r in records if not r['present']], 'records':records})
        report['archive']['duplicate_annotation_contents'] = [ns for ns in (list(v) for v in _group_json(z).values()) if len(ns)>1]
        raw_jd=backup_root/'raw-images'
        primary=next(d for d in report['datasets'] if d['format']=='COCO')
        recovery=[]
        for r in primary['records']:
            if r['present']: continue
            candidate=raw_jd/r['name']
            item={'image':r['name'],'backup_path':str(candidate),'present':candidate.is_file()}
            if item['present']:
                raw=candidate.read_bytes()
                item['sha256']=hashlib.sha256(raw).hexdigest()
                with Image.open(io.BytesIO(raw)) as image:
                    item['dimensions_match']=list(image.size)==r['annotation_dimensions']; image.verify()
            recovery.append(item)
        report['archive']['missing_coco_image_backup_candidates']=recovery

    base = backup_root/'coco-exports'
    folders = sorted(p.name for p in base.iterdir() if p.is_dir()) if base.is_dir() else []
    for folder in folders:
        records = []
        parts = []
        for split in ['train','valid','test']:
            parent = base/folder/split
            path = parent/'_annotations.coco.json'
            if not path.exists():
                parts.append({'split': split, 'annotation_file_present':False,
                              'image_files_present': len(list(parent.glob('*.jpg'))) if parent.exists() else 0})
                continue
            d,p = coco(json.loads(path.read_text()), str(path), split, lambda n: (parent/n).read_bytes(), lambda n: (parent/n).is_file())
            records.extend(d['records'])
            parts.append({k:v for k,v in d.items() if k!='records'})
            if p and split=='train': previews.append(preview_coco(p,folder+' / train'))
        report['datasets'].append({'source':str(base/folder),'format':'COCO export','parts':parts,'splits':summarize(records), 'records':records})

    yroot=backup_root/'yolo-export'
    records=[]
    errors=collections.Counter()
    metadata={p.name:p.read_text() for p in yroot.glob('*') if p.name in {'data.yaml','README.dataset.txt','README.roboflow.txt'}}
    for split in ['train','valid','test']:
        for path in sorted((yroot/split/'images').glob('*')):
            if path.suffix.lower() not in {'.jpg','.jpeg','.png'}: continue
            label=yroot/split/'labels'/(path.stem+'.txt')
            classes=collections.Counter()
            polygons=[]
            if label.exists():
                for line in label.read_text().splitlines():
                    try:
                        values=[float(x) for x in line.split()]
                        if not values: continue
                        cls=int(values[0])
                        if cls!=values[0]: errors['noninteger_class']+=1
                        classes[str(cls)]+=1
                        poly=values[1:]
                        if len(poly)<6 or len(poly)%2: errors['not_segmentation_polygon']+=1
                        if not all(math.isfinite(x) and 0<=x<=1 for x in poly): errors['invalid_normalized_coordinate']+=1
                        polygons.append((cls,poly))
                    except ValueError: errors['unparseable_label']+=1
            else: errors['missing_label_file']+=1
            raw=path.read_bytes()
            try:
                with Image.open(io.BytesIO(raw)) as im:
                    dimensions=list(im.size); im.verify()
            except Exception: errors['unreadable_image']+=1; dimensions=None
            r={'name':path.name,'family':family(path.name),'domain':domain(path.name),'split':split,'classes':{'fruit':classes.get('0',0)},'raw_class_ids':dict(classes),'label_present':label.exists(),'sha256':hashlib.sha256(raw).hexdigest(),'actual_dimensions':dimensions}
            records.append(r)
            if split=='train' and domain(path.name)=='tenniscourt' and not any(x=='yolo' for x in getattr(audit,'preview_tags',[])):
                fake=[{'category_id':c,'segmentation':[[v*dimensions[i%2] for i,v in enumerate(p)]]} for c,p in polygons]
                previews.append(preview_coco((raw,fake,{0:'fruit'},path.name),'YOLO export: raw class 0 (mapping to verify)'))
                audit.preview_tags=['yolo']
    report['datasets'].append({'source':str(yroot),'format':'YOLO segmentation','metadata':metadata,'splits':summarize(records), 'label_errors':dict(errors), 'raw_class_ids':dict(sum((collections.Counter(r['raw_class_ids']) for r in records),collections.Counter())), 'records':records})

    for d in report['datasets']:
        d['cross_split_filename_families']=overlaps(d['records'],'family')
        d['cross_split_exact_image_duplicates']=overlaps(d['records'],'sha256')
    exports=[d for d in report['datasets'] if d['format'] in {'COCO export','YOLO segmentation'}]
    for a,b in itertools.combinations(exports,2):
        af={r['family'] for r in a['records']}; bf={r['family'] for r in b['records']}
        hashes_a={r['sha256'] for r in a['records'] if r.get('sha256')}; hashes_b={r['sha256'] for r in b['records'] if r.get('sha256')}
        a_train={r['family'] for r in a['records'] if r['split']=='train'}
        b_test={r['family'] for r in b['records'] if r['split']=='test'}
        report['comparison'].append({'a':a['source'],'b':b['source'],'shared_filename_families':len(af&bf),'shared_exact_image_hashes':len(hashes_a&hashes_b),'a_train_families_in_b_test':sorted(a_train&b_test)})
    report_path=out/'audit.json'
    report_path.write_text(json.dumps(report,indent=2))
    if previews:
        sheet=Image.new('RGB',(1440,455*math.ceil(len(previews)/2)),'#20252b')
        for i,p in enumerate(previews): sheet.paste(p,((i%2)*720,(i//2)*455))
        sheet.save(out/'annotation-previews.jpg',quality=90)
    brief={**report,'datasets':[{**{k:v for k,v in d.items() if k not in {'records','parts','metadata','missing_images'}},
           'missing_image_count':sum(not r.get('present',True) for r in d['records']),
           'part_errors':[{k:v for k,v in part.items() if k in {'source','split','annotation_file_present','image_files_present','geometry_or_read_errors','missing_images'}} for part in d.get('parts',[])]}
           for d in report['datasets']]}
    brief['report_path']=str(report_path)
    print(json.dumps(brief,indent=2))


def _group_json(z):
    groups=collections.defaultdict(list)
    for n in z.namelist():
        if n.endswith('.json'): groups[hashlib.sha256(z.read(n)).hexdigest()].append(n)
    return groups


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--backup-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    audit(args.archive,args.backup_root,args.output)
