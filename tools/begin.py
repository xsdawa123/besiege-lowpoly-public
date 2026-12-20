# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
"""Start every new mesh project here. Keep legacy benchmark drivers separate."""
from pathlib import Path
import argparse,subprocess,sys,json
from parts import write,read
tools=Path(__file__).resolve().parent
def run(file,*args):
 subprocess.run([sys.executable,str(tools/file),*map(str,args)],check=True)
def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('action',choices=['start','structure','profiles','study','budget','seal','local','observe','compare','check','finish','inspect','hybrid','residual','seams','relief','recover','savecheck','surface','surface-trial','iterate','draft','audit'])
 parser.add_argument('project',type=Path)
 parser.add_argument('--zip','--source',dest='zip',type=Path)
 parser.add_argument('--baseline',type=Path,help='Frozen draft folder for per-direction audit')
 parser.add_argument('--save',type=Path,help='Replay an actual BSG against its approved draft and source')
 parser.add_argument('--model',type=Path)
 parser.add_argument('--records',type=Path)
 parser.add_argument('--pixels',type=int,default=144)
 parser.add_argument('--report',default='candidate')
 parser.add_argument('--reference',type=Path)
 parser.add_argument('--seed',default='review')
 parser.add_argument('--budget',type=int,default=150)
 parser.add_argument('--part',help='One observed part for local inspection, include its interface peers in build()')
 parser.add_argument('--factor',type=float,default=2.5)
 parser.add_argument('--tolerance',type=float,default=.028)
 a=parser.parse_args();p=a.project
 if Path(a.report).name!=a.report or a.report in ['.','..','source','input','inventory','']:parser.error('Use a fresh candidate folder name')
 src=p/'input/mesh.npz';inv=p/'inventory';plan=p/'plan.json'
 if a.action=='surface-trial':
  if not a.records or a.baseline or a.save or a.reference or a.model:parser.error('Supply current decoded --records as the baseline')
  from surface_search import trial
  result=trial(p,a.records,p/a.report,a.pixels)
  print('Diagnostic proposal only',p/a.report/'proposal.json')
  if not result or result['needs_review']:sys.exit(2)
  return
 if a.action=='surface':
  if not a.records or a.save or a.reference or a.model:parser.error('Supply decoded --records and optional --baseline')
  from surface_checkpoint import resume
  result=resume(p,a.records,p/a.report,a.baseline,a.pixels)
  print('Diagnostic only',p/a.report/'summary.json')
  if result['needs_review']:sys.exit(2)
  return
 if (a.baseline or a.save) and a.action!='audit':parser.error('--baseline and --save require audit')
 if a.save and a.baseline:parser.error('Compare revisions and save drift in separate reports')
 if a.part and a.action!='local':parser.error('--part is only for local checks')
 if a.action in ('structure','profiles','study','budget','seal','local'):
  import structure, local_review as local
  current=local.active(p)
  if a.action=='structure':
   structure.template(p)
   if current:local.template(p)
   return
  if a.action in ('profiles','local','budget') and not current:
   parser.error('Start a fresh project for the feature-level review. Keep old locks intact.')
  ledger=read(p/'structure.json')['parts']
  if a.action=='profiles':
   _,ids,tri,pieces=structure.source(p)
   local.atlas(p,ledger,tri,ids)
   if read(inv/'inventory.json').get('feature_watch'):
    from feature_watch import catalog
    catalog(p,ledger,tri,ids,pieces)
   print('Review isolated profiles and assembled context in',p/'profiles/index.json')
  elif a.action=='budget':
   from feature_contract import study
   _,ids,tri,_=structure.source(p)
   study(p,ledger,ids,tri,False)
   write(p/'budget-suggestion.json',local.allocate(ledger,a.budget))
   print('Nonbinding allocation:',p/'budget-suggestion.json')
  elif a.action=='local':
   if not a.records:parser.error('Supply --records trusted author folder')
   from visual import draft
   draft(p,a.records,p/a.report,a.budget,local_only=True,part=a.part)
  else:
   if current:
    local.validate(p,ledger)
    if a.action=='seal':
     local.check_partitions(p)
     local.mapping(p,ledger)
   structure.verify(p,a.budget,seal=a.action=='seal',studying=a.action=='study')
  return
 if a.action in ('draft','iterate') and a.pixels<100:parser.error('Cycle requires at least 100 pixels')
 if a.action in ('draft','audit'):
  if not a.records:parser.error('Pass --records trusted_seed (draft) or protocol.json (audit)')
  from visual import draft,audit
  if a.action=='draft':
   draft(p,a.records,p/a.report,a.budget)
   from quality_cycle import cycle
   if cycle(p,p/a.report,a.budget,a.pixels)['status']!='checked':sys.exit(2)
  else:
   if not a.model or a.model.name!='all.glb':parser.error('Supply --model folder/all.glb with matching controls')
   result=audit(p,a.model.parent,a.records,p/a.report,a.budget,a.pixels,a.seed,a.reference,a.baseline,a.save)
   if result['flags']:sys.exit(2)
  return
 if a.action=='iterate':
  if not a.records or a.reference or a.model:parser.error('Supply --records measured_seed only')
  if a.zip:
   from ingest import load as load_original
   if not (p/'structure.lock.json').exists():parser.error('Run start --source, observe, structure and seal separately before iterate')
   if load_original(a.zip)[3]!=read(p/'input/input.json')['hash']:parser.error('Different source')
  from flow import run as optimize
  optimize(p,a.records,p/a.report,a.budget)
  from quality_cycle import cycle
  if cycle(p,p/a.report/'selected',a.budget,a.pixels)['status']!='checked':sys.exit(2)
  return
 if a.action=='savecheck':
  if not a.records or not a.model or a.model.suffix.lower()!='.bsg':parser.error('Supply --model input.bsg and matching --records folder')
  from from_save import stage
  from assembly import check
  from cast_replay import form
  # Isolate the output from all source and game paths.
  dest=Path.cwd()/a.report
  stage(p,a.records,a.model,dest)
  check(dest,dest/'original/all.glb',dest/'audit',a.budget)
  form(dest,dest/'replay')
  from arc_views import validate
  validate(dest,dest/'replay')
  if read(dest/'audit/result.json')['flags'] or read(dest/'replay/views.json')['review']:sys.exit(2)
  return
 if a.action=='start':
  if not a.zip:parser.error('Supply --zip')
  p.mkdir(parents=True,exist_ok=True)
  if any((p/n).exists() for n in ['inventory','input','plan.json']):parser.error('Use a fresh project')
  run('ingest.py',a.zip,p/'input')
  run('parts.py','scan',src,inv)
  inventory=read(inv/'inventory.json')
  inventory['workflow']=6
  inventory['local_review']=1
  inventory['feature_watch']=1
  write(inv/'inventory.json',inventory)
  info=read(p/'input/input.json')
  draft=[dict(name=name,select={'group':[i]}) for i,name in enumerate(info['groups'])]
  write(p/'draft.json',draft)
  # Keep the lightweight ingest path usable on machines without the ray backend.
  try:
   from feature_scan import scan as reference_scan
   from optics import raw_mesh
   from parts import digest as mesh_digest
   from surface_priority import inspect as measure_surface
   from hybridfit.codec import dump
   original=raw_mesh(p)
   guide=measure_surface(original)
   guide.update(source=mesh_digest(src))
   dump(p/'surface-source.json',guide)
   ref=reference_scan(original,pixels=max(240,a.pixels),key=a.seed)
   ref.update(source=mesh_digest(src),model=None)
   write(p/'features-source.json',ref)
   print('Inspect surface-source.json and features-source.json before allocating the part budget.')
  except ModuleNotFoundError as error:
   if not (error.name or '').startswith('embreex'):raise
   print('Reference depth scan pending. Install the ray backend and run feature_scan.py.')
  print('Review inventory/details.json by material and connected piece, including short branches and small islands.')
  print('Inspect islands, patches, hidden details and interfaces. Create plan.json before observe. Define critical cross-part regions in interfaces.json and part layers in layers.json before compare. Use inspect for adaptive camera shots.')
  return
 def review(action,model=None):
  folder=p/(a.report if model else 'source')
  args=[action,src,inv,'--plan',plan,'--report',folder,'--pixels',a.pixels]
  if model:args+=['--model',model]
  run('parts.py',*args)
  if action=='measure':run('part_atlas.py',folder,folder/'atlas.html')
 if a.action in ('relief','recover'):
  if not a.model:parser.error('Supply --model path/to/all.glb')
  from repair_relief import run as repair
  dest=p/a.report
  model=a.model
  if a.action=='recover':
   from seams import run as inspect_seams
   dest.mkdir(exist_ok=False)
   audit=inspect_seams(p,model,dest/'seams',True,a.budget)
   if audit['status']=='rejected':raise ValueError('Rejected upstream seams')
   if audit['changed']:model=dest/'seams/candidate/all.glb'
   dest=dest/'repair'
  report=repair(p,model,dest,a.budget)
  if report['all']['flags']:sys.exit(2)
  return
 if a.action=='seams':
  if not a.model:parser.error('Supply --model path/to/all.glb')
  from seams import run as inspect_seams
  from seam_review import summarize
  report=inspect_seams(p,a.model,p/a.report,True,a.budget)
  summarize(p/a.report/'seams.json')
  if report['status'] in ('review','rejected','candidate_needs_review'):sys.exit(2)
  return
 if a.action=='observe':
  review('measure')
  print('Inspect atlas.html, complete structure and review. New projects: run profiles, inspect the images, study, budget, bind both protocols, seal and test local.')
  return
 review('check')
 if a.action=='check':
  if (p/'interfaces.json').exists():
   import datetime
   dest=p/'source'/('probes_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.json')
   run('windowcheck.py',p,dest)
  else:print('Source ledger only. Register interfaces.json and repeat check before fitting.')
  return
 if not a.model:parser.error('Supply --model')
 if a.action=='residual':
  run('residual.py',p,a.model.parent,p/a.report,'--seed',a.seed)
  return
 if a.action in ('hybrid','finish'):
  import structure
  structure.verify(p,a.budget)
 if a.action=='finish':
  from quality_cycle import require_pass
  require_pass(p,a.model.parent)
 if a.action=='hybrid':
  from hybridfit.project import project
  project(p,a.model,p/a.report,a.budget,a.factor,a.tolerance)
  return
 if a.action=='inspect':
  if not a.seed.isalnum():parser.error('Use letters and digits for the view seed')
  from parts import digest
  path=p/a.report
  path.mkdir(parents=True,exist_ok=False)
  mode='auto'+a.seed
  regions=p/'regions.json'
  if not regions.exists():
   regions=path/'global.json';write(regions,{})
  write(path/'sealed.json',dict(model=digest(a.model),source=digest(src),regions=digest(regions),mode=mode))
  run('evaluate.py',src,a.model,path/'model',mode,regions)
  args=[src,path/'views','--model',a.model,'--errors',path/'model'/(mode+'.npz'),'--seed',a.seed]
  for field in ['frame','focus']:
   if (p/(field+'.json')).exists():args.extend(['--frame' if field=='frame' else '--regions',p/(field+'.json')])
  bad=None
  if a.reference:
   from evaluate import compare
   run('evaluate.py',src,a.reference,path/'benchmark',mode,regions)
   if digest(path/'model'/(mode+'_directions.json'))!=digest(path/'benchmark'/(mode+'_directions.json')):raise ValueError('inconsistent cameras')
   bad=compare(read(path/'benchmark'/(mode+'.json')),read(path/'model'/(mode+'.json')))
   args.extend(['--reference',a.reference])
  write(path/'deviations.json',bad)
  run('cameras.py',*args)
  if digest(a.model)!=read(path/'sealed.json')['model']:raise ValueError('Candidate changed')
  if bad:print('Regional deviations',bad);sys.exit(2)
  if bad is None:print('No approved baseline, inspect the source and candidate together.')
  return
 def joints(strict):
  cfg=p/'interfaces.json'
  result=p/a.report/'interfaces'/'results.json'
  if not cfg.exists():
   if result.exists():raise ValueError('Missing interfaces.json for this candidate')
   print('No interfaces.json. Assembly gaps and recesses have NOT been verified.')
   return
  if strict and result.exists():
   from parts import digest
   if read(result)['config']!=digest(cfg):raise ValueError('Interface plan changed. Compare again in a fresh report.')
  run('interfaces.py',p/a.report,cfg,*(['--strict'] if strict else []))
 if a.action=='compare':
  review('measure',a.model)
  joints(False)
  if a.model.with_name('skins.json').exists():
   from seams import run as inspect_seams
   inspect_seams(p,a.model,p/a.report/'seams',True,a.budget)
   from seam_review import summarize
   summarize(p/a.report/'seams/seams.json')
  else:
   print('No ID73 controls. Curved seam checks pending after hybrid conversion.')
  if (p/'layers.json').exists():
   from parts import digest
   write(p/a.report/'layers.lock.json',dict(sha256=digest(p/'layers.json')))
  return
 review('check',a.model)
 if a.model.with_name('skins.json').exists():
  from parts import digest
  record=p/a.report/'seams'/'seams.json'
  if not record.exists():raise ValueError('Run compare in a new report for the seam audit')
  report=read(record)
  if any(report[k]!=digest(path) for k,path in [
     ('model',a.model),('source',src),('xml',a.model.with_name('skins.blocks.xml')),
     ('implementation',tools/'seams.py'),('plan',plan)]):
   raise ValueError('Stale seam audit. Repeat compare.')
  if report['status']!='no_trigger':
   print('Review seam warnings in',record,'before accepting the model')
   sys.exit(2)
 if (p/a.report/'layers.lock.json').exists() and not (p/'layers.json').exists():raise ValueError('Missing layers.json for this candidate')
 if (p/'layers.json').exists():
  from assembly import check as assembly_check
  import datetime
  dest=p/a.report/('assembly_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
  cfg=p/'interfaces.json'
  if not cfg.exists() or not (p/a.report/'interfaces/results.json').exists():raise ValueError('compare with interfaces.json first')
  from parts import digest
  if read(p/a.report/'interfaces/results.json')['config']!=digest(cfg):raise ValueError('Configuration changed')
  if digest(p/'layers.json')!=read(p/a.report/'layers.lock.json')['sha256']:raise ValueError('Layer assignment changed')
  if assembly_check(p,a.model,dest,a.budget)['flags']:sys.exit(2)
 else:
  print('No layers.json: layer and dual-resolution checks not performed')
  joints(True)
 count=len(set(k for row in read(plan) for k in row.get('units',[])))
 if count<1 or count>a.budget:raise ValueError(('budget',count,a.budget))
 print('Review ledger complete for',count,'units. Verify assembly, openings, topology and overall quality separately.')
if __name__=='__main__':
 try:main()
 except subprocess.CalledProcessError as e:sys.exit(e.returncode)
