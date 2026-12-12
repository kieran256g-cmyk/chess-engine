import gzip,json,sys
from pathlib import Path
sys.path.insert(0,'tools')
from teacher_arena import run,starts
from teacher_data import key
if __name__=='__main__':
    d=Path('teacher-results').resolve()
    used=set()
    for p in d.glob('*.json'):
        o=json.loads(p.read_text())
        if isinstance(o,dict):used.update(r['id'] for r in o.get('starts',[]))
    with gzip.open(d/'quiet-training-leaves.json.gz','rt') as f:
        forbidden={key(r['fen']) for r in json.load(f)}
    roster=[r for r in starts(d,22,910524,set(),"confirmation-games.json.gz") if key(r['fen']) not in forbidden][:16]
    assert len(roster)>=14
    print('Quiet confirmation: fresh colour pairs',len(roster),flush=True)
    run(str(Path('target/release/kieran-chess').resolve()),d,('teacher-quiet','original'),
        'quiet-confirmation',roster,8,55,185)
