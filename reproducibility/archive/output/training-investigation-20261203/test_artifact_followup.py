import numpy as np
from artifact_followup import best_of, geometric
from pair_graph_followup import graph_stats

def test_reranking_exact_small_population():
    scores=np.array([[1.,2.,3.,4.],[-1.,-1.,-1.,-1.]])
    assert np.allclose(best_of(scores,2),[20/6,-1])
    assert np.allclose(best_of(scores,1),scores.mean(1))
    assert np.allclose(best_of(scores,4),scores.max(1))

def test_metric_reconstruction_preserves_known_linear_reward_changes():
    points=np.array([[-2.,0],[0.,0],[2.,0],[0.,1],[1.,1],[.2,1],[1.4,1]])
    reward=2*points[:,0]+3
    labels=['teacher-0','teacher-1','teacher-2','original-0','original-1','current-0','current-1']
    records=[dict(left=i,right=j,quadratic_metric=float(np.sum((points[i]-points[j])**2)),
        reward_difference=float(reward[i]-reward[j]),left_label=labels[i],right_label=labels[j])
        for i in range(7) for j in range(i+1,7)]
    row=dict(prompt_id=0,local_metric_reward_check=dict(samples=7,records=records),
        samples=[dict(original_pickscore=reward[3+i],adapted_pickscore=reward[5+i]) for i in range(2)],
        transport_improvement=0)
    result=geometric(row)
    assert np.allclose(result['teacher_axis_predicted_gain'],[.4,.8])
    assert result['teacher_axis_prediction_rmse']<1e-10
    assert abs(result['centroid_progress_fraction']+.12)<1e-10

def test_pair_graph_repetition_does_not_connect_components():
    bank={i:float(i) for i in range(4)}
    assert graph_stats(bank,[(0,1),(2,3)]*8)==(2,.5)
    assert graph_stats(bank,[(0,1),(2,3),(1,2)])==(1,1.)
