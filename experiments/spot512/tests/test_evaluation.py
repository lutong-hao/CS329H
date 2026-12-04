import pytest
from experiments.spot512.analyze_evaluation import summarize

def test_confidence_interval_resamples_prompts_and_weights_them_equally():
    rows=[{'prompt_id':p,'seed':j,'score':20+gain,'base_score':20,'feature_drift_squared':.1}
          for p,count,gain in [(0,8,1),(1,2,-1)] for j in range(count)]
    result=summarize(rows,replicates=10000)
    assert result['mean_pickscore_change']==0
    assert result['prompt_bootstrap_95_ci']==[-1.,1.]

def test_duplicate_prompt_seed_is_not_a_second_observation():
    row={'prompt_id':1,'seed':2,'score':21,'base_score':20,'feature_drift_squared':.1}
    with pytest.raises(AssertionError):summarize([row,row])
