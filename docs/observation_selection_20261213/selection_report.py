"""Generate the same report for the pilot and the full experiment."""
from selection_art import chart
from selection_metrics import PRIMARY
from selection_rules import FILTERS

REPRESENTATIVES=('corridor/0700','office/0220','office/0255','pipes/0645','meadow/6541','terrace/0283')


def fmt(x):
    return '—' if x is None else f'{x:.5f}' if isinstance(x,float) else str(x)


def report(root,data,summary,scenes,meta):
    scope='equal_weight_5' if len(scenes)==5 else 'partial'
    label='5개 장소 균등 평균' if len(scenes)==5 else '부분 실행 · '+', '.join(scenes)
    methods=list(dict.fromkeys(r['method'] for r in data['fixed'] if r['region']=='M'))
    methods=[x for x in ['D','P+','angle','static','G','C','H','N','Q',*FILTERS,'PF','D-Oracle','P+-Oracle'] if x in methods]
    singles=[x for x in 'GCHNQ' if x in methods]
    index={(r['table'],r['method'],r['region'],r['scope'],r['metric'],r['baseline'],r['bucket'],r['stage']):r for r in summary}
    def lookup(table,method,region,metric,group=scope,base='D',bucket='',stage=''):
        return index.get((table,method,region,group,metric,base,bucket,stage),{})
    def val(*a,**kw):
        return lookup(*a,**kw).get('mean')
    def fixed(name,key='mae',group=scope,region='M'):
        return val('fixed',name,region,key,group)
    def full(name,key,group=scope):
        return val('full',name,'U',key,group,'')
    def pair(key,base='D',name='F',group=scope):
        return val('pairs',name,'common',key,group,base)
    def by(name,key,bucket='all'):
        return val('by_candidate_count',name,'M2',key,bucket=bucket)
    def filt(name,key,stage='post',region='M2'):
        return val('filter',name,region,key,stage=stage)
    def availability(name,key):
        return val('availability',name,'M2',key)
    lines=['# 실험 9 · 정답 없이 분할셀 관측 선택',f'{label} · {len(data["timing"])}개 시점 · 기준 커밋 `{meta["commit"]}`']
    def table(header,rows):
        lines.append('\n'.join(['| '+' | '.join(header.split())+' |','|'+'---|'*len(header.split())]+[
            '| '+' | '.join(map(fmt,row))+' |' for row in rows]))
    def direction(gain):
        if gain is None:return '결측'
        return '감소' if gain>1e-9 else '증가' if gain< -1e-9 else '동률'
    def counts(row):
        return '/'.join(str(row[x]) for x in ('improved','tied','worse'))
    table('방법 M_MAE 회수율(%) 피복률(%) L64 네방식_공통MAE 공통픽셀 공통면적(%)',
          [[n,fixed(n),fixed(n,'recovery'),*[full(n,key) for key in ('coverage_pct','L64','four_mae','four','four_pct')]] for n in PRIMARY])
    gain=fixed('F','gain')
    rec=fixed('F','recovery')
    lines.extend([f'**사전 지정한 F 대 D**에서 고정 영역 M의 MAE는 {abs(gain):.5f} {direction(gain)}했다. '
                  f'거리 선택의 개선 가능량은 {fixed("D","excess"):.5f}, 회수율은 {fmt(rec)}%다. '
                  f'전체 렌더링의 L64는 {abs(pair("gain_L64")):.5f} {direction(pair("gain_L64"))}했다. '
                  f'두 방식의 공통 MAE는 {abs(pair("gain")):.5f} {direction(pair("gain"))}했고 피복률 변화는 {pair("coverage_change_pp"):+.5f}%p였다.',
                  '회수율은 장소별 평균을 균등하게 합친 뒤 100 × (D − 방법) / (D − D-Oracle)로 계산했다. '
                  '모든 오차 감소량은 기준에서 비교값을 뺐다. 피복률과 경계 지표의 변화량은 비교값에서 기준을 뺐다. '
                  '빈 분모는 —로 표시한다. 주 표의 공통 영역은 P+·D·PF·F 네 화면의 교집합이다.',
                  '## 9A · 선택과 평가 분리',
                  '24개 합성 검산에서 같은 입력을 두고 정답만 바꾸면 F의 이득이 +32에서 −32로 뒤집혔다. '
                  '실사진에서는 목표 카메라 기하만 전달하고, 원본·검정·시드 9 순열 정답을 평가 측에 두어 세 번 계산했다. '
                  '점수, 제외 표시, 최종 선택, 승자 점, 피복 마스크, RGB의 해시가 같았다. '
                  '모든 시점의 선택을 저장한 다음 실험 8의 U·M·M2, 정수 오차 합과 분모, 기본 세 방식의 피복률과 L64를 대조했다. '
                  f'보류 시점은 {meta["held"]}이다. [검증](verification.json) · [재현 CSV](reproduction.csv) · [합성](synthetic.png)',
                  '## 9B · 단독 기준과 대조군',
                  'G는 공통 좌표의 상대 깊이 차이, C는 RGB 차이, H는 투영 피복, N은 촬영 정면성, Q는 원본 깊이 신뢰도다. '
                  'static은 원본 점 수, angle은 목표 방향과 촬영 방향을 쓴다. P가 비우는 곳은 P+에서 D로 채운다. '
                  'P는 M을 비울 수 있어 전체 렌더링에만 포함했다. 오라클은 평가 단계에서만 사용했다.',
                  ('Q 미실행 사유 '+str(meta['Q_not_run']) if meta.get('Q_not_run') else
                   'Q를 실행했다. 공동 추론의 depth_conf는 같은 헤드에서 1 + exp(logit)로 계산되며 모델의 시각화 코드도 촬영본 전체에 같은 하한을 쓴다. '
                   '원본 파일 해시, 순서, 자르기, 해상도, RGB, 카메라 및 깊이로 복원한 좌표를 확인했다. 색 정확도에 대한 보정 확률로 해석하지 않는다.')])
    table('방법 M_MAE M2_MAE M감소 회수율(%) 최적일치(%) 전부동률제외(%) 선택변경(%)',
        [[n,fixed(n),fixed(n,region='M2'),fixed(n,'gain'),fixed(n,'recovery'),by(n,'best_cell_pct'),
          by(n,'distinct_best_cell_pct'),by(n,'changed_cell_pct')] for n in methods])
    lines.append('다음 표의 비율 분모는 M2에 나온 셀 또는 그 면적이다. 적용 영역의 두 MAE는 같은 좌표에서 비교했다. '
                 '두 후보에서는 G와 C가 대칭이므로 보류한다. 후보 셋 이상이어도 공통 좌표가 4개 미만이면 D로 돌아간다.')
    table('기준 적용셀(%) 적용면적(%) 적용영역_D 적용영역_방법 최악_2개(%) 최악_3개이상(%)',
          [[n,availability(n,'usable_cell_pct'),availability(n,'usable_area_pct'),
            fixed(n,'D_mae',region='applicable_M2'),fixed(n,region='applicable_M2'),
            by(n,'distinct_worst_cell_pct','2'),by(n,'distinct_worst_cell_pct','3plus')] for n in [*singles,'F']])
    lines.extend(['![고정 영역과 회수율](fixed.png)','![후보 수와 적용 범위](candidates.png)',
                  '## 9C · 제외한 선택의 손익',
                  'F는 G가 중앙값보다 0.005 초과, C가 6 초과, 피복이 최댓값의 70% 미만이면 한 번에 제외한다. '
                  '최대 피복이 4픽셀 미만이면 H를 생략한다. 모두 제외되면 전부 복구한다. PF는 부모의 허용 행동 중 최종 제외된 관측을 고르는 셀 수를 최소화한다. '
                  '느슨한 조건은 0.010·12·50%, 엄격한 조건은 0.0025·3·85%로 고정했다.',
                  f'F가 바꾼 셀에서 줄어든 오차는 전체 M의 MAE로 환산하면 {fixed("F","saved_mae"):.5f}, 늘어난 오차는 {fixed("F","lost_mae"):.5f}였다. '
                  '최적 후보가 여러 개일 때 하나라도 남으면 최적 집합을 잃지 않은 것으로 센다. 마지막 열의 분모는 복구 후 제외가 남은 M2 셀이다.'])
    table('방법 이득 손실 순감소 복구(%) 최적전부제외_전(%) 후(%) 제외셀만_후(%)',
          [[n,fixed(n,'saved_mae'),fixed(n,'lost_mae'),fixed(n,'gain'),filt(n,'restored_cell_pct'),
            filt(n,'lost_best_cell_pct','pre'),filt(n,'lost_best_cell_pct'),filt(n,'lost_best_cell_pct',region='excluded_M2')] for n in FILTERS])
    lines.extend(['![제외 손익](tradeoffs.png)','## 9D · 전체 화면',
                  'L은 U 안에서 채운 픽셀의 색 오차와 빈 픽셀 비용을 더해 U 면적으로 나눴다. 한 번 저장한 선택을 λ=64·32·128에 공통으로 썼다. '
                  '다음 표는 각 기준과 F가 모두 그린 영역에서 평가한다. R은 출처 경계 비율, J는 경계당 변화 오차, S는 전체 이웃 대비 경계 오차다.'])
    table('기준→F 공통(%) MAE감소 피복변화(%p) L64감소 L32감소 L128감소 ΔR(%p) ΔJ ΔS',
        [[n,*[pair(k,n) for k in ('common_pct','gain','coverage_change_pp','gain_L64','gain_L32','gain_L128','delta_R','delta_J','delta_S')]]
         for n in ('D','P+','PF','F-GC','F-GH','F-CH')])
    lines.append('![피복률과 쌍별 공통 색 오차](render.png)')
    table('방법 피복률(%) 채운곳_MAE 색기여 구멍기여64 L64 D대비_공통MAE감소',
          [[n,*[full(n,k) for k in ('coverage_pct','filled_mae','color_term','hole_term64','L64')],pair('gain',name=n)]
           for n in ['P',*[x for x in methods if 'Oracle' not in x]]])
    lines.append('## 장면별 결과와 민감도')
    table('범위 M감소 회수율(%) 피복변화(%p) L64감소 공통MAE감소 ΔS',
          [[g,fixed('F','gain',g),fixed('F','recovery',g),*[pair(k,group=g) for k in ('coverage_change_pp','gain_L64','gain','delta_S')]]
           for g in [*scenes,scope,'frames',*['without_'+s for s in scenes]]])
    table('범위 개선/동률/악화 유효시점 유효장소',
          [[label_,counts(row),row['n'],row['scenes']] for label_,row in [('M',lookup('fixed','F','M','gain'))]+[
          (key,lookup('pairs','F','common',key)) for key in ['gain','coverage_change_pp','gain_L64','delta_S']]])
    table('장면 시점 M감소 공통MAE감소 피복변화(%p) L64감소 ΔS',
          [[r['scene'],r['frame'],float(next(x['gain'] for x in data['fixed']
               if x['scene']==r['scene'] and x['frame']==r['frame'] and x['region']=='M' and x['method']=='F')),
            *[float(r[k]) for k in ('gain','coverage_change_pp','gain_L64','delta_S')]]
           for r in data['pairs'] if r['baseline']=='D' and r['method']=='F'])
    lines.append('## 사전 지정 대표 시점')
    lines.append('금색은 바뀐 셀 또는 실제 출처가 달라진 픽셀이다. 새 피복은 녹색, 사라진 피복은 자홍색이다. '
                 '색 오차 감소는 파랑, 증가는 주황이고 ±32에서 고정했다. 두 화면에서 출처가 달라진 픽셀이 가장 많은 96×96 창을 확대한 뒤 동점은 위·왼쪽 순으로 정했다.')
    for sub in REPRESENTATIVES:
        if (root/sub/'compare.png').exists():
            crop=f'[확대]({sub}/crop.png)' if (root/sub/'crop.png').exists() else '출처 변화 없음'
            lines.append(f'[{sub} 전체]({sub}/compare.png) · {crop}')
    lines.extend(['## 범위와 재현',
                  '이전 연구에서 살펴본 자료를 다시 사용했다. 새 장면에 대한 일반화, 깊이 자체의 개선이나 실시간 수행을 주장할 수 없다. '
                  'PF와 F의 차이에는 결정 절차의 영향도 있다. 임계값을 조정하거나 주 비교를 변경하지 않았다.',
                  'timing.csv는 초 단위 벽시계 시간이다. preprocess_scene은 같은 장소의 행에 반복된다. '
                  '기존 가시성·대조군 계산, 공유 투영, 점수, 선택, 전체 방법 렌더링, 정답 평가, 그림과 저장을 분리했다. '
                  'three_trials_inclusive는 검증 반복을 포함하므로 더하지 않는다. 장면 병렬 실행의 경합이 포함된다.',
                  '[시점별 집계](summary.csv) · [고정 영역](fixed.csv) · [후보 수별](by_candidate_count.csv) · [적용 범위](availability.csv) · [제외](filter.csv) · [전체](full.csv) · [쌍별](pairs.csv) · [시간](timing.csv) · [환경](run.json)',
                  '`'+meta['command']+'`'])
    (root/'RESULTS.md').write_text('\n\n'.join(lines)+'\n')
    chart(root,'fixed','9B / 9C    Fixed-owner pixels','Equal scene weight. Negative recovery means higher error than D.',
          methods,[('MAE on M',[fixed(n) for n in methods]),('Recovered gap (%)',[fixed(n,'recovery') for n in methods])])
    labels=[(n,str(k)) for k in range(2,6) for n in [*singles,'F']]
    chart(root,'candidates','9B    Candidate count and applicability','M2 cells. All tied minima count as correct. Missing denominators are n/a.',
          [f'k={k}   {n}' for n,k in labels],[(label_,[by(n,key,k) for n,k in labels]) for label_,key in
                                             [('Optimal choice (%)','best_cell_pct'),('Applicable (%)','usable_cell_pct')]])
    chart(root,'tradeoffs','9C    Benefit and harm','Both columns use 3 x all M pixels as denominator.',list(FILTERS),
          [(label_,[fixed(n,key) for n in FILTERS]) for label_,key in [('MAE saved','saved_mae'),('MAE lost','lost_mae')]])
    labels=['P',*[x for x in methods if x!='D' and 'Oracle' not in x]]
    chart(root,'render','9D    Full render vs D','Positive values indicate more coverage or less error. Common masks vary by pair.',labels,
          [(label_,[pair(key,name=n) for n in labels]) for label_,key in [('Coverage change (pp)','coverage_change_pp'),('Common MAE reduction','gain')]])
