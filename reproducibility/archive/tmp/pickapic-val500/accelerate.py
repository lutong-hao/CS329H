from pathlib import Path
stage = Path('tmp/pickapic-val500')
p = stage/'score_pickscore.py'
s = p.read_text()
s = s.replace('    count = 0\n    with Path(\'pickscore-predictions.tmp\').open(\'w\') as stream:', '''    prefix = [json.loads(line) for line in Path('pickscore-fp32-prefix.jsonl').read_text().splitlines()]
    assert len(prefix) % 16 == 0 and 0 < len(prefix) < 500
    count = 0
    cutoff = .2
    calibration_errors = []
    refined = 0
    with Path('pickscore-predictions.tmp').open('w') as stream:''')
a=s.index('            pictures = ')
b=s.index('            assert torch.isfinite(margins).all()',a)
s = s[:a]+'''            if count < len(prefix):
                prior = prefix[count:count + len(rows)]
                assert [x['ranking_id'] for x in prior] == [x['ranking_id'] for x in rows]
                if count >= 32:
                    stream.writelines(json.dumps(row) + '\\n' for row in prior)
                    count += len(rows)
                    continue
            pictures = [read_image(row[f'jpg_{side}']) for side in (0, 1) for row in rows]
            text = processor(text=[row['caption'] for row in rows], padding=True, truncation=True, max_length=77, return_tensors='pt')
            pixels = processor(images=pictures, return_tensors='pt')['pixel_values']
            text_features = F.normalize(model.text_projection(model.text_model(**text).pooler_output), dim=-1)

            def rank(pixel_batch, prompts, amp):
                with torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
                    pooled = model.vision_model(pixel_values=pixel_batch).pooler_output
                image_features = F.normalize(model.visual_projection(pooled.float()), dim=-1)
                a, b = (model.logit_scale.exp() * (prompts.repeat(2, 1) * image_features).sum(-1)).chunk(2)
                return a - b

            margins = rank(pixels, text_features, True)
            if count < len(prefix):
                baseline = torch.tensor([row['margins']['PickScore v1'] for row in prior])
                errors = (margins-baseline).abs()
                calibration_errors.extend(errors.tolist())
                cutoff = max(cutoff, 4 * float(errors.max()))
                margins = baseline
            else:
                close = torch.where(margins.abs() <= cutoff)[0]
                refined += len(close)
                if len(close):
                    margins[close] = rank(pixels[torch.cat([close,close+len(rows)])],text_features[close],False)
'''+s[b:]
s = s.replace("precision='float32', rows=count", "precision='FP32 prefix; BF16 vision with FP32 projection and near-tie rechecks for remaining rows', rows=count, fp32_prefix=len(prefix), refined_pairs=refined, near_tie_margin_cutoff=cutoff, calibration_max_abs_margin_error=max(calibration_errors)")
(stage/'score_pickscore_fast.py').write_text(s)
p = stage/'score_rae.py'
s = p.read_text()
a = s.index('    margins = {name: [] for name in names}')
b = s.index('        completed = start + len(group)', a)
s = s[:a]+'''    margins = {name: [] for name in names}
    baseline = build_head("clip_score", dim=768).eval()
    scorers = dict([(names[0], baseline), *heads.items()])
    cutoffs = {name: 1e-6 for name in names}
    calibration = {name: 0.0 for name in names}
    refined = 0

    def rank(photos, text, amp):
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
            image = torch.from_numpy(encoder.encode_jpegs(photos)).float()
        result = {}
        for name, head in scorers.items():
            left, right = head(image, text.repeat(2, 1)).chunk(2)
            result[name] = left - right
        return result

    for start in range(0, len(rows), 16):
        group = rows[start:start + 16]
        captions = [row["caption"] for row in group]
        photos = [jpeg(row[f"jpg_{side}"]) for side in (0, 1) for row in group]
        text = torch.from_numpy(encoder.encode_texts(captions)).float()
        values = rank(photos, text, True)
        if start < 32:
            exact = rank(photos, text, False)
            for name in names:
                error = float((values[name] - exact[name]).abs().max())
                calibration[name] = max(calibration[name], error)
                cutoffs[name] = max(cutoffs[name], 4 * error)
            values = exact
        else:
            close = torch.where(torch.stack([values[name].abs() <= cutoffs[name] for name in names]).any(dim=0))[0]
            refined += len(close)
            if len(close):
                subset = close.tolist()
                exact = rank([photos[i + n] for n in (0,len(group)) for i in subset],text[close],False)
                for name in names:
                    values[name][close] = exact[name]
        for name in names:
            assert torch.isfinite(values[name]).all()
            margins[name].extend(values[name].tolist())
'''+s[b:]
s=s.replace('pairs=len(rows), encoder=clip, device=str(device), models=metadata)', 'pairs=len(rows), encoder=clip, device=str(device), models=metadata,\n                  precision="BF16 vision, FP32 text and heads, FP32 rechecks of near ties for all heads",\n                  calibration_pairs=32, calibrated_max_errors=calibration, near_tie_cutoffs=cutoffs, refined_pairs=refined)')
(stage/'score_rae_fast.py').write_text(s)
