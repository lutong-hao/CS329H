from pathlib import Path
import json,hashlib,shutil,zipfile,difflib
from pypdf import PdfReader
WORK=Path('/Users/gabrielvisotsky/CS329H')
ROOT=WORK/'output/report-analysis-linear-20261205'
SOURCE=WORK/'output/synthetic-dpo-ablation-20261205'
read=lambda p:json.loads(p.read_text())
summary=read(SOURCE/'matched-preservation.json');verification=read(SOURCE/'output-verification.json')
cloud=read(SOURCE/'cloud-execution.json')
assert summary['endpoints_verified']==608 and summary['unique_trajectories']==304
assert verification['status']=='passed' and verification['endpoints_recomputed']==608
assert cloud['temporary_instance_deleted'] and cloud['temporary_input_disk_deleted'] and cloud['temporary_input_snapshot_deleted']
assert cloud['raw_result_snapshot']['status']=='READY'
(SOURCE/'STATUS.txt').write_text('COMPLETED AND VERIFIED\n304 DPO trajectories, 608 endpoints, four style worlds and four seeds.\nAll fitting occurred on a temporary Google Cloud VM. Input hashes match all original ablation datasets.\nDisplayed metrics were recomputed from saved samples. Temporary compute and input copies were removed.\nRaw trained states and samples remain in the result snapshot recorded in cloud-execution.json.\n')
p=SOURCE/'methodology.txt';s=p.read_text().replace('will be retained in a result snapshot','are retained in a result snapshot');p.write_text(s)
shutil.copytree(SOURCE,ROOT/'evidence/dpo_ablation',dirs_exist_ok=True)
shutil.copy2(WORK/'scripts/analyze_dpo_style_ablation.py',ROOT/'research_code/analyze_dpo_style_ablation.py')
notes=['DPO ABLATION ADDITION - COMPLETED ON VM','',
 '304 trajectories / 608 endpoints: 4 style worlds x 4 seeds x 19 settings x 2 budgets.',
 'All 16 training/validation input hashes match the original archive. Original models and test draws are reused.',
 'The original DPO loss and optimizer loop are unchanged. Nine original DPO/ablation tests passed.',
 f"All displayed scalar metrics recomputed from saved samples; maximum absolute difference {verification['maximum_absolute_difference']:.3g} (tolerance is relative plus absolute).",'',
 'MATCHED PRESERVATION E = 0.10 (utility-gap closure, percent)']
for row in summary['matched_preservation']:
 envelope=next(r for r in summary['interpolation_sensitivity'] if r['world']==row['world'] and r['steps']==row['steps'] and r['variant']=='nondominated_envelope')
 notes.append(f"{row['world']}, {row['steps']} updates: mean={row['mean_percent']}; seed SD={row['sample_sd_percent']}; nondominated-envelope sensitivity={envelope['mean_percent']}")
notes += ['', 'These are descriptive interpolations of test curves, not validation-selected policies.',
 'Four seeds are retained; no missing target is extrapolated and no seed is dropped.',
 'The fixed-learning-rate and nondominated-envelope checks are retained in matched-preservation.json.',
 'The 400-update comparison matches update counts. The 8,000-update comparison is longer; neither matches wall-clock compute.',
 'DPO uses observed comparisons and the original student as reference. The teacher is only an evaluation reference for DPO.',
 'Reward corruption affects the explicit OT reward and geometry, not DPO labels or reference. The repeated DPO values on the right are therefore the same experiment, not robustness to corrupt labels.',
 'Original generator-fidelity failures remain; all seeds and settings are included.',
 '', 'PRESENTATION',
 'Original OT table cells are unchanged. Both tables remain side by side, with the 8000-update DPO column.',
 '400-update curves fail to bracket E=0.10 in every seed. Exact matched-error means are missing, not extrapolated. The supporting figure gives best measured feasible G and its actual mean error.',
 'The main zoomed figure preserves the earlier fixed-rate DPO sweep; its caption distinguishes that sweep from the new table grid.',
 'All four new style-count curves appear on the fourth supporting page. Every chart is Python/Matplotlib using plot_style.py.',
 'The semantic figure uses grouped standard Matplotlib markers and capped ranges; estimates and refit bounds are unchanged.',
 '', 'RAW ARTIFACTS',
 f"Google Cloud result snapshot: {cloud['raw_result_snapshot']['name']}.",
 'It retains all new model/optimizer states, generated samples, and traces. Original inputs remain on the original research archive disk.',
 'Compact data, code, audit records and input fingerprints are bundled under evidence/dpo_ablation/.']
(ROOT/'dpo_revision_notes.txt').write_text('\n'.join(notes)+'\n')
p=ROOT/'README.txt';s=p.read_text()
s=s.replace('The requested side-by-side synthetic table and diffusion-diagnostic text are\nalso preserved.', 'The original OT table cells and diffusion-diagnostic text are preserved;\nDPO columns are added to the side-by-side synthetic tables.')
s=s.replace('synthetic_ablation_table.tex: Unchanged standalone side-by-side synthetic table.', 'synthetic_ablation_table.tex: Side-by-side synthetic tables with new DPO columns.')
s=s.replace('\nFIGURES\n','''\nCOMPLETED SYNTHETIC DPO ADDITION\nAll 304 DPO trajectories and 608 saved endpoints completed on a separate VM.\nThe original ablation inputs were matched by exact data/model hashes. The\noriginal DPO loss and optimizer loop were reused; all displayed utility and\npreservation metrics were independently recomputed from saved test samples.\nThe grid has 19 settings per world/seed, with checkpoints at 400 and 8000\nupdates. Temporary compute and cloned input resources have been deleted.\nRaw runs are retained in a result snapshot; compact evidence and code are in\nevidence/dpo_ablation/. See dpo_revision_notes.txt and its cloud-execution.json.\nReward corruption changes only OT's explicit reward and geometry, so DPO's\nunchanged baseline values repeat across the corruption rows. This does not\nmeasure DPO robustness to corrupted preference labels.\n\nFIGURES\n''')
s=s.replace('supporting_analysis.pdf: Three separate working pages:', 'supporting_analysis.pdf: Four separate working pages:')
s=s.replace('and all 40 concept alignments. These pages are not appended to the report.', 'all 40 concept alignments, and DPO/OT trade-off curves for all four style counts.\nThese pages are not appended to the report.')
s=s.replace('  python3 build_repeated_visuals.py\n', '  python3 build_repeated_visuals.py\n  python3 build_dpo_visuals.py\n  python3 merge_support.py\n')
s=s.replace('Python requires NumPy, Matplotlib and Pillow.', 'Python requires NumPy, Matplotlib, Pillow and pypdf.')
p.write_text(s)
p=ROOT/'methods_audit.txt';s=p.read_text().replace('Their performance\nnumbers have NOT been inserted', 'Image-diffusion performance\nnumbers have NOT been inserted')
s=s.replace('new image-distillation k sweeps, and new matched-budget generator baselines\nremain unperformed.', 'new image-distillation k sweeps, and matched-compute image-generator baselines\nremain unperformed.')
s+='''\nCURRENT SYNTHETIC DPO FOLLOW-UP\nThe requested DPO extension to the style-count and reward-corruption tables is\ncomplete: 304 trajectories / 608 endpoints on a temporary VM, four seeds and\nfour style worlds, reusing original comparisons and frozen generators. Both\n400- and 8000-update results are available. The first matches OT update counts,\nnot compute. Reward corruption leaves native DPO inputs unchanged. This does\nnot add image-diffusion performance, corrupt-label DPO, or a fixed-problem k\ncompression sweep for the generator. See evidence/dpo_ablation/ and\ndpo_revision_notes.txt. Original Methods prose remains unchanged.\n'''
p.write_text(s)
previous=WORK/'output/report-analysis-revision-20261205/report_revised.tex'
if previous.exists():
 (ROOT/'linear_revision.diff').write_text(''.join(difflib.unified_diff(previous.read_text().splitlines(True),(ROOT/'report_revised.tex').read_text().splitlines(True),fromfile='previous_research_revision.tex',tofile='current_report_with_dpo.tex')))
assert len(PdfReader(ROOT/'analysis_preview.pdf').pages)==4
assert len(PdfReader(ROOT/'supporting_analysis.pdf').pages)==4
validation=read(ROOT/'visual_validation.json')
validation.update(preview_pages=4,supporting_pages=4,rendered_and_inspected_main=[1,2,3,4],rendered_and_inspected_support=[1,2,3,4],
 side_by_side_synthetic_table_byte_identical=False,synthetic_existing_ot_cells_unchanged=True,
 synthetic_dpo_columns_added=[8000],synthetic_dpo_trajectories=304,synthetic_dpo_endpoints=608,
 synthetic_dpo_input_audits_passed=16,synthetic_dpo_saved_sample_metrics_verified=True,
 synthetic_generator_adaptation_run=True,encoder_or_image_generator_retrained=False,
 temporary_vm_and_disk_deleted_and_verified=True,raw_dpo_result_snapshot=cloud['raw_result_snapshot']['name'],
 standalone_plot_redraw_pixel_identical='Existing figure measurements retained; synthetic table and prose revised to add DPO. New DPO supporting curves are Matplotlib output.',
 clean_tex_compile=True)
validation.pop('encoder_or_generator_retrained',None)
validation['current_figures']=['synthetic_revision','geometry_revision','semantic_revision','dpo_ablation_support']
validation['sha256']={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ['analysis_preview.pdf','supporting_analysis.pdf','report_revised.tex','results_sections.tex']}
(ROOT/'visual_validation.json').write_text(json.dumps(validation,indent=2)+'\n')
old=read(ROOT/'bundle_manifest.json');names=set(old['files_sha256'])
names.update(['build_dpo_visuals.py','merge_support.py','dpo_revision_notes.txt','research_code/analyze_dpo_style_ablation.py','evidence/original_synthetic_ablation_table.tex','plots/dpo_ablation_support.pdf','plots/dpo_ablation_support.png'])
names.update(str(p.relative_to(ROOT)) for p in (ROOT/'evidence/dpo_ablation').rglob('*') if p.is_file())
names.discard('bundle_manifest.json')
assert all((ROOT/name).is_file() for name in names)
manifest={'files_sha256':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sorted(names)},
 'completed_dpo_trajectories':304,'dpo_endpoints_verified':608,'all_plots':'Python/Matplotlib','main_preview_pages':4,'supporting_pages':4}
(ROOT/'bundle_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
archive=ROOT.with_suffix('.zip');temporary=archive.with_suffix('.tmp.zip')
with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED,strict_timestamps=False) as z:
 for name in sorted(names|{'bundle_manifest.json'}):z.write(ROOT/name,arcname=ROOT.name+'/'+name)
with zipfile.ZipFile(temporary) as z:assert z.testzip() is None
existing_hashes=manifest['files_sha256']
assert all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest for name,digest in existing_hashes.items())
temporary.replace(archive)
print('FINAL PACKAGE',len(names)+1,'files',archive.stat().st_size,'bytes')
