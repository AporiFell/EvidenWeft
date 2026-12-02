"""Build private sheets of byte-verified SDK attachments for source review."""
import argparse
from collections import OrderedDict
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw

from audit import read, write


def review(record, store, out):
    references = {a['reference']:a for a in record['attachments'] if a.get('reference')}
    items = OrderedDict()
    for claim in record['claims']:
        for ref in claim['resolved_references']:
            key = ref.get('reference')
            if key not in references:
                continue
            attachment = references[key]
            parent = attachment.get('parent')
            if parent in references:
                items[parent] = references[parent]
            items[key] = attachment
    seen_roles = set()
    for a in record['attachments']:
        if a['kind'] != 'original':
            continue
        witness = set(a.get('witness_candidates',[]))
        if witness - seen_roles:
            items[a['reference']]=a
            seen_roles.update(witness)
    out.mkdir()
    evidence = []
    photos = []
    for ref,row in items.items():
        sha = row['attachment_id'].removeprefix('sha256:')
        if len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha):
            raise ValueError('Unexpected attachment digest')
        file = store/sha[:2]/sha
        if not file.is_file():
            evidence.append({'reference':ref,'status':'attachment_bytes_unavailable'})
            continue
        data = file.read_bytes()
        if sha256(data).hexdigest() != sha:
            raise ValueError('Attachment hash differs from SDK receipt')
        with Image.open(BytesIO(data)) as im:
            if list(im.size) != row['size']:
                raise ValueError('Attachment dimensions differ from SDK receipt')
            photo = im.convert('RGB')
            photo.thumbnail((260,178))
            photos.append((photo,f"{row['kind']} at PTS {row['exact_pts']}   {ref[:14]}"))
        evidence.append({'reference':ref,'status':'verified','sha256':sha,
                         'exact_pts':row['exact_pts'],'kind':row['kind']})
    for page in range(0,len(photos),12):
        block = photos[page:page+12]
        sheet = Image.new('RGB',(1080,220*((len(block)+3)//4)),(238,238,238))
        labels = ImageDraw.Draw(sheet)
        for i,(photo,label) in enumerate(block):
            x,y = 270*(i%4),220*(i//4)
            sheet.paste(photo,(x+5,y+5))
            labels.text((x+5,y+190),label,fill=(30,30,30))
        sheet.save(out/f'attachments-{1+page//12}.png')
    write(out/'verified.json',evidence)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--blind',type=Path,required=True)
    p.add_argument('--attachment-store',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    a.out.mkdir()
    for label,record in read(a.blind).items():
        review(record,a.attachment_store,a.out/label)


if __name__=='__main__':
    main()
