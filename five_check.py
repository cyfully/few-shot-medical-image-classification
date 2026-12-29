"""Read-only release checks. Run with --raw to verify the exploratory swap predictions."""
from five_tables import *
from pptx import Presentation
from pypdf import PdfReader
from zipfile import ZipFile
import argparse, re
from sklearn.metrics import balanced_accuracy_score

def check(raw):
    logs=rows(OUT/'swap_trials.csv')
    assert len(logs)==600
    plan=load(OUT/'swap_design.json')
    assert sha(ROOT/'five_swap.py')==plan['code'] and sha(OUT/'summary.csv')==plan['main']
    for ds in CL:
        with np.load(bundle(ds,'swapped')) as z:pred=z['pred']
        with np.load(bundle(ds,'agent')) as z:own=z['pred']
        if raw:
            with np.load(target(ds)) as f:y=f['test_labels'].reshape(-1)
        for j,r in enumerate(episodes(ds)):
            np.testing.assert_array_equal(pred[j,r['seed']],own[j])
            if raw:
                rr=[u for u in logs if u['dataset']==ds and int(u['shot'])==r['shot'] and int(u['seed'])==r['seed']]
                for w in range(10):
                    np.testing.assert_allclose(float(rr[w]['ba']),100*balanced_accuracy_score(y,pred[j,w]))
    for r in rows(OUT/'swap_summary.csv'):
        d=r['dataset'];k=int(r['shot'])
        a=np.array([float(u['ba']) for u in logs if u['dataset']==d and int(u['shot'])==k]).reshape(10,10)
        b=(a.sum()-a.trace())/90
        np.testing.assert_allclose([a.trace()/10,b,a.trace()/10-b],[metric(d,k),float(r['other']),float(r['delta'])])
    pres=ROOT/'docs/five'
    p=pres/'slides.pptx'
    slides=Presentation(p).slides
    script=(pres/'talk.md').read_text('utf8')
    assert len(slides)==19
    elapsed=0
    for i,s in enumerate(slides):
        tm,talk=s.notes_slide.notes_text_frame.text.split('\n',1)
        assert talk.strip() in script and tm in script
        if i<13:
            a,b,c,e=map(int,re.findall(r'\d+',tm))
            assert 60*a+b==elapsed
            elapsed=60*c+e
        if i:assert '?' not in s.shapes[3].text and '？' not in s.shapes[3].text
    assert elapsed==600
    def tab(i):return [[c.text for c in r.cells] for r in next(x.table for x in slides[i-1].shapes if x.has_table).rows]
    assert tab(10)==ci_table() and tab(11)==matrix() and tab(16)==matrix(HEADS)+swaps() and tab(17)==few_table()
    for i,d in enumerate(CL):
        for j,m in enumerate(HAND):assert tab(4)[j+1][i+1]==val(d,5,m)
        for j,m in enumerate(EXPERTS[:3]):assert tab(7)[j+1][i+1]==val(d,5,m)
        for j,m in enumerate(DEEP[1:]):assert tab(6)[j+1][i+1]==val(d,5,m)
    assert {r.target_ref for r in slides[12].part.rels.values() if r.reltype.endswith('/slide')}=={f'slide{i}.xml' for i in range(14,20)}
    guide=ROOT/'docs/five/report.docx'
    with ZipFile(guide) as z:assert z.testzip() is None
    for pdf,n in [(p.with_suffix('.pdf'),19),(guide.with_suffix('.pdf'),5),(ROOT/'paper/five.pdf',6)]:
        r=PdfReader(pdf);assert len(r.pages)==n,(pdf,len(r.pages))
        text=''.join(''.join(pg.extract_text().split()) for pg in r.pages)
        assert '??' not in text and 'NaN' not in text
        for s in ('93.95','92.05','96.70','96.93','50.12','63.52'):
            assert s in text,(pdf,s)
        if n==6:assert r.pages[5].extract_text().startswith('References')
    for link in re.findall(r'\]\(([^)]+)\)',(ROOT/'README.md').read_text('utf8')):
        if not link.startswith('https:'):assert (ROOT/link).exists(),link
    print('Ready: 19 slides/600 seconds, all notes, 6 jumps, 3 PDFs, core tables, 60 own + 540 alternative weight decisions.')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--raw',action='store_true')
    check(ap.parse_args().raw)
