"""Command-line comparison of two texts."""
import argparse,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
TEXT_A='Я вошёл в комнату, закрыл дверь и подумал о вчерашнем разговоре. Затем решил написать сестре.'
TEXT_B='На улице стоял человек в сером пальто. Начальник велел ему немедленно вернуться на работу.'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',choices=['profile','agency','authorship'],default='profile')
    p.add_argument('--a',default=TEXT_A);p.add_argument('--b',default=TEXT_B)
    p.add_argument('--a-file',type=Path);p.add_argument('--b-file',type=Path)
    p.add_argument('--explain',action='store_true')
    args=p.parse_args()
    a=args.a_file.read_text(encoding='utf-8-sig') if args.a_file else args.a
    b=args.b_file.read_text(encoding='utf-8-sig') if args.b_file else args.b
    if not a.strip() or not b.strip():p.error('Нужны два непустых текста.')
    engine=ROOT/'engine';out=ROOT/'outputs';out.mkdir(exist_ok=True)
    entry={'profile':'compare_profile_hybrid.py','agency':'compare_agency.py','authorship':'compare_author_v7.py'}[args.task]
    cmd=[sys.executable,str(engine/entry),'--a',a,'--b',b]
    if args.task=='profile':
        cmd+=['--device','cpu','--output',str(out/'profile_latest.json')]
        if not args.explain:cmd+=['--brief']
    elif args.task=='agency':cmd+=['--cpu']
    else:cmd+=['--json-out',str(out/'authorship_latest.json')]
    # Isolated processes avoid the legacy module-global student version switch.
    return subprocess.call(cmd,cwd=engine)

if __name__=='__main__':raise SystemExit(main())
