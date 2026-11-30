"""Six-prompt throughput diagnostic; not a full training/evaluation experiment."""
import argparse
import json
from pathlib import Path
from .config import Config, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'geometry', 'train'))
    args = parser.parse_args()
    root = Path('output/source').resolve()
    if args.stage == 'prepare':
        from huggingface_hub import HfApi
        from .comparisons import data, rows, sha
        from .experiment import prepare_model_cache
        source = Path('output/benchmark-input').resolve()
        manifest = data(root, 4, 2, source/'manifest.jsonl', source/'images', allow_unlabeled=True)
        records = rows(manifest)
        assert all(len(r['images']) == 64 for r in records)
        cfg = Config.load('distillation/configs/gce-benchmark.json')
        import torch
        cfg.precision = 'bf16' if torch.cuda.is_bf16_supported() else 'fp16'
        cfg.output = str(root)
        cfg.prompts = str(root/'train-prompts.jsonl')
        cfg.comparison_manifest_sha256 = sha(manifest)
        cfg.teacher_revision = cfg.comparison_manifest_sha256
        cfg.teacher_model = 'cached SDXL-family images'
        Path(cfg.prompts).write_text(''.join(json.dumps({'prompt': r['prompt']})+'\n'
                                           for r in records if r['split']=='train'))
        api = HfApi()
        for model, revision in (('student_model', 'student_revision'), ('pickscore_model', 'pickscore_revision'),
                                ('pickscore_processor', 'processor_revision')):
            setattr(cfg, revision, api.model_info(getattr(cfg, model), revision=getattr(cfg, revision)).sha)
        write_json(root/'resolved-config.json', cfg.to_dict())
        write_json(root/'prepared-models.json', prepare_model_cache(cfg))
    else:
        cfg = Config.load(root/'resolved-config.json')
        if args.stage == 'geometry':
            from .comparisons import build_geometry
            build_geometry(cfg)
        else:
            from .experiment import train_stage
            train_stage(cfg)


if __name__ == '__main__':
    main()
