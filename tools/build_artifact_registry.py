"""Publish completed local artifacts; never move or modify source artifacts."""
import collections, hashlib, json, os, pathlib, re, shutil, socket
R=pathlib.Path('/data/OuXiaoyu/Time-Series-Library-FPEM/results')
D=R/'artifact_registry'
D.mkdir(exist_ok=True)
rows=[]; skipped=[]; hashes={}; byhash={}; a0choices=collections.defaultdict(list)
def read(p):
 try: return json.loads(p.read_text())
 except (ValueError,OSError): return {}
def digest(p):
 s=p.stat(); key=(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)
 if key not in hashes:
  h=hashlib.sha256()
  with p.open('rb') as f:
   for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
  hashes[key]=h.hexdigest()
 return hashes[key]
def save(p,obj):
 p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_name(p.name+'.tmp'); tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n'); os.replace(tmp,p)
def link(src,dst):
 src=pathlib.Path(src); dst.parent.mkdir(parents=True,exist_ok=True)
 if dst.exists():
  if digest(dst)!=digest(src): raise RuntimeError('archive collision: '+str(dst))
 else:
  try: os.link(src,dst)
  except OSError: shutil.copy2(src,dst)
 byhash.setdefault(digest(src),str(dst))
 return str(dst)
def metadata(src,dst):
 for p in src.iterdir():
  if p.is_file() and p.suffix in ('.json','.jsonl','.csv','.npz'):
   # Snapshot metadata; do not hardlink mutable source metrics/configs.
   target=dst/p.name; target.parent.mkdir(parents=True,exist_ok=True)
   shutil.copy2(p,target)
def caseparts(key):
 m=re.fullmatch(r'([^/]+)/([^/]+)/pred_(\d+)/seed_(\d+)',key)
 return m.groups() if m else None
def base(kind,parts,exog,run):
 b,d,h,s=parts
 return D/kind/d/('pred_'+h)/exog/b/('seed_'+s)/run
def add_a0(src,parts,exog,run,origin,extra,priority):
 if not src.is_file(): return
 expected=extra.get('A0_sha256')
 sha=digest(src)
 if expected and sha!=expected:
  skipped.append({'source':str(src),'reason':'A0 hash mismatch'}); return
 dest=base('A0',parts,exog,run)
 cp=link(src,dest/'checkpoint.pt')
 record={'kind':'A0','backbone':parts[0],'dataset':parts[1],'horizon':int(parts[2]),'seed':int(parts[3]),'exog':exog,'run':run,'source':str(src),'checkpoint':cp,'sha256':sha,'origin':origin,'metadata':extra}
 save(dest/'provenance.json',record); rows.append(record)
 a0choices[dest.parent].append((priority,src.stat().st_mtime_ns,dest.name))
 return dest

# Paired A0: require the whole pilot completion marker and both arm metrics.
for root in sorted(R.glob('fpem_periodic_token_a0*')):
 for pilot in sorted(root.glob('pilot_*')):
  protocol=read(pilot/'protocol.json'); comp=read(pilot/'comparison.json')
  if not (pilot/'complete').is_file() or not all(k in comp for k in ('baseline','token')): continue
  try: parts=(protocol['backbone'],protocol['dataset'],str(protocol['pred_len']),str(protocol['seed']))
  except KeyError: continue
  for arm,exog in [('baseline','exog_off'),('token','exog_on')]:
   dst=add_a0(pilot/arm/'best_val.pt',parts,exog,root.name,'same_round_'+arm,{'protocol':protocol,'metrics':comp[arm]},30 if 'global' in root.name else 20)
   if dst: metadata(pilot,dst/'metadata'); metadata(pilot/arm,dst/'metadata'/arm)

# Legacy A0: local manifest paths only; missing assets never fetched from peers.
for mf in sorted(set(R.glob('fpem_eiil3*/asset_audit/manifest.jsonl')) | set(R.glob('fpem_eiil3*/audit/manifest.jsonl'))):
 for line in mf.read_text().splitlines():
  try: a=json.loads(line)
  except ValueError: continue
  parts=caseparts(a.get('case_key',''))
  if not parts or not a.get('A0_ckpt'): continue
  src=pathlib.Path(a['A0_ckpt'])
  if not src.is_file(): continue
  cfg=read(pathlib.Path(a.get('base_run_config','/nonexistent')))
  exog='exog_on' if cfg.get('exog_token_enabled',False) else 'exog_off'
  run='legacy__'+mf.parents[1].name+('__audit' if mf.parent.name=='audit' else '')
  dst=add_a0(src,parts,exog,run,'legacy_manifest',a,10)
  if dst:
   for key in ('base_run_config','a0_original_config'):
    p=pathlib.Path(a.get(key,'/nonexistent'))
    if p.is_file(): shutil.copy2(p,dst/(key+'.json'))

cases=[]
for root in sorted(R.glob('fpem*')):
 for mp in sorted(root.glob('cases/**/metrics.json')):
  src=mp.parent; m=read(mp)
  # Token full has an intermediate 'complete'; only downstream_complete counts.
  if 'periodic_token_eiil3' in root.name:
   complete=(src/'downstream_complete').is_file() and m.get('status')=='downstream_complete'
  else: complete=(src/'complete').is_file() and m.get('status') in ('complete','downstream_complete')
  if not complete: continue
  parts=caseparts(m.get('case_key',m.get('case','')))
  if not parts: continue
  exog='exog_on' if m.get('A0_source_checkpoint') or 'periodic_token' in root.name else 'exog_off'
  dest=base('experiments',parts,exog,root.name)
  metadata(src,dest/'metadata')
  pts={p.name:link(p,dest/'_assets'/p.name) for p in src.glob('*.pt')}
  cases.append((src,dest,parts,exog,root.name,m,pts))

def resolve(sha): return byhash.get(sha) if sha else None
missing=[]
for src,dest,parts,exog,run,m,pts in cases:
 ident=m.get('identities',{}); a0sha=m.get('A0_sha256',ident.get('A0_sha256'))
 deps={'A0':resolve(a0sha),'router':pts.get('router.pt') or resolve(ident.get('router_sha256')),
       'original_R3':pts.get('A0_no_F03_r3.pt') or resolve(ident.get('r3_sha256')),
       'original_F03':pts.get('selected_safe_head.pt') or resolve(ident.get('old_f03_sha256'))}
 versions=m.get('versions',{})
 specs=[('F03','selected_safe_head.pt',versions.get('F03',m.get('F03'))),
        ('R3','A0_no_F03_r3.pt',versions.get('R3',m.get('pure_R3'))),
        ('F03+R3_forward','Safe_F03_r3.pt',versions.get('F03+R3(forward-control)',versions.get('F03+R3'))),
        ('F03+R3_reverse','selected_r3_aware_f03.pt',versions.get('F03+R3(reverse)',m.get('new_F03_after_fixed_R3'))),
        ('R3_trick','r3_trick.pt',versions.get('R3(trick)',m.get('r3_trick',{}).get('scores')))]
 known={x[1] for x in specs}|{'router.pt','a0_head.pt'}
 specs += [('ablation_'+pathlib.Path(name).stem,name,None) for name in pts if name not in known]
 for variant,name,scores in specs:
  if name not in pts: continue
  out=dest/variant; checkpoint=link(pathlib.Path(pts[name]),out/'checkpoint.pt')
  required={'A0':deps['A0'],'router':deps['router']}
  if variant=='F03+R3_forward': required['F03']=deps['original_F03']
  if variant=='F03+R3_reverse': required['R3']=deps['original_R3']
  # Context records the exact fixed components needed to reconstruct inference.
  for k,v in required.items():
   if v: link(pathlib.Path(v),out/'dependencies'/(k+'.pt'))
  absent=[k for k,v in required.items() if not v]
  record={'kind':variant,'backbone':parts[0],'dataset':parts[1],'horizon':int(parts[2]),'seed':int(parts[3]),'exog':exog,'run':run,'source':str(src/name),'checkpoint':checkpoint,'sha256':digest(src/name),'A0_sha256':a0sha,'dependencies':required,'missing_dependencies':absent,'inference_ready':not absent,'scores':scores,'selection_split':m.get('selection_split'),'selection':m.get('selection'),'source_metrics':str(dest/'metadata/metrics.json')}
  if variant=='R3_trick': record['protocol_note']='Deliberate target mismatch control: train on Y-F03, apply correction to A0; not ordinary R3.'
  save(out/'provenance.json',record); rows.append(record)
  if absent: missing.append({'checkpoint':checkpoint,'missing':absent})
 save(dest/'dependencies.json',deps)

for parent,choices in a0choices.items():
 target=max(choices)[2]; tmp=parent/'preferred.tmp'; alias=parent/'preferred'
 if alias.is_symlink() and pathlib.Path(os.readlink(alias)).name not in {x[2] for x in choices}: continue
 if tmp.is_symlink(): tmp.unlink()
 if alias.exists() and not alias.is_symlink(): raise RuntimeError('preferred must be a symlink')
 tmp.symlink_to(target,target_is_directory=True); os.replace(tmp,alias)
index=D/'index.jsonl'; temp=D/'index.jsonl.tmp'
if index.is_file():
 seen={x['checkpoint'] for x in rows}
 for line in index.read_text().splitlines():
  previous=json.loads(line)
  if previous['checkpoint'] not in seen and pathlib.Path(previous['checkpoint']).is_file():
   rows.append(previous); byhash.setdefault(previous['sha256'],previous['checkpoint'])
temp.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows)); os.replace(temp,index)
save(D/'by_sha256.json',byhash)
report={'host':socket.gethostname(),'A0':sum(x['kind']=='A0' for x in rows),'completed_experiment_cases':len(cases),'variants':dict(collections.Counter(x['kind'] for x in rows if x['kind']!='A0')),'missing_dependencies':missing,'skipped':skipped,'source_files_modified':False}
save(D/'catalog_report.json',report)
assert all(pathlib.Path(x['checkpoint']).is_file() for x in rows)
print(json.dumps({**report,'missing_dependencies':len(missing),'skipped':len(skipped)},ensure_ascii=False))
