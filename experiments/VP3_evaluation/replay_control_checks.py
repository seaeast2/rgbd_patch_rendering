"""Verify aligned and color-perturbed synthetic controls across all 60 poses."""
import json
from experiments.VP3_evaluation.replay_footprint import LOG, input_dir, result
import numpy as np
def same(a,b,skip=()):
    with np.load(a) as x,np.load(b) as y:
        assert set(x.files)==set(y.files)
        for k in x.files:
            if k not in skip: np.testing.assert_array_equal(x[k],y[k],err_msg=f"{a}: {k}")
def main():
    plain='synthetic-crossed'
    bias='synthetic-crossed-biased-selection-granularity'
    aligned='synthetic-aligned'
    for i in range(60):
        f=f'{i:03}.npz'
        same(result(2,aligned)/'VP2_B3/VP2_buffers'/f,result(2,aligned)/'VP2_B4/VP2_buffers'/f,['fallback'])
        same(result(5,aligned+'-B3')/'VP5_buffers'/f,result(5,aligned+'-B4')/'VP5_buffers'/f)
        same(input_dir(plain)/'VP0_gt'/f,input_dir(bias)/'VP0_gt'/f)
        for m in ('B3','B4'):
            same(result(2,plain)/f'VP2_{m}/VP2_buffers'/f,result(2,bias)/f'VP2_{m}/VP2_buffers'/f)
    srcs=[json.loads((input_dir(n)/'manifest.json').read_text())['views'] for n in (plain,bias)]
    with np.load(srcs[0][0]['prediction']) as a,np.load(srcs[1][0]['prediction']) as b:
        key='rgb_processed'
        count=int(np.any(a[key]!=b[key],axis=-1).sum())
        assert count==9600,count
    checks={'cases':[aligned,plain,bias],'poses':60,'aligned_B3_B4_geometry_and_selections_match':True,'aligned_gaussian_buffers_match':True,'crossed_vs_biased_target_and_point_buffers_match':True,'biased_source_pixels':count}
    (LOG/'control_verification.json').write_text(json.dumps(checks,indent=2)+'\n')


if __name__ == "__main__":
    main()
